// ============================================================================
// Wave-79 Exhaustive Pure-CPU Verification Suite for On-Demand OpticPak 756x756
//
// Zero GPU calls! Verifies:
//   1. Real on-disk safetensors under /mnt/models/companions/opticpak_c2b_756/:
//        - vision_mmproj_ema_bf16.safetensors (276/276 BF16 tensors, 3.34 GB)
//        - opticpak_anchored_reentry_ema_bf16.safetensors (3 BF16 tensors, 528 KB)
//        - vision_twin_heads.safetensors (5 F32 tensors, 1.58 MB)
//   2. Zero-permanent-VRAM mmap host store + exact intra-layer Attn/FFN split
//   3. Training-exact C-2b AnchoredReEntry (RMSNorm(h_final - mu, 1e-12) + h_mid)
//   4. VisionTwinHeads F32 loader + defect logit parity + fail-closed rejections
//   5. Staging budget, activation aliasing non-overlap, borrowed-arena fit & latency [C]
//   6. Built-in pure-C++20 PNG / Baseline-JPEG / BMP / PPM decoders & data: URI parser
//      tested against REAL PNG/RGBA/Gray/JPEG/BMP fixtures in nefon/tests/vision/media/
//   7. Aspect-preserving resize, bicubic + CLIP normalization, 14x14 patchify,
//      and exact [IMG]=10 / [IMG_BREAK]=12 / [IMG_END]=13 Tekken v15 tokens
//   8. End-to-end training-exact Pixtral forward (Mistral-native 2D axial RoPE,
//      complex adjacent-pair rotation, pre_mm_projector_norm BEFORE channel-major
//      F.unfold PatchMerger, GELU tanh)
//      and full compatibility with hf::nemochonk::omni::EmbedOverrideTable::validate()!
//
// Compile & run (pure CPU, ASan+UBSan):
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -fsanitize=address,undefined
//       -Inefon/include -Inefon/third_party nefon/tests/test_w79_opticpak_cpu.cpp
//       -o /tmp/w79_opticpak/test_w79_opticpak_cpu && /tmp/w79_opticpak/test_w79_opticpak_cpu
// ============================================================================

#include "nemochonk_opticpak_runtime.hpp"
#include "nemochonk_omni_shm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace op = hf::nemochonk::opticpak;
namespace omni = hf::nemochonk::omni;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) {                                                              \
            ++g_passed;                                                          \
        } else {                                                                 \
            ++g_failed;                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        }                                                                        \
    } while (0)

const std::string kOpticPakDir = "/mnt/models/companions/opticpak_c2b_756";
const std::string kMmprojPath = kOpticPakDir + "/vision_mmproj_ema_bf16.safetensors";
const std::string kReentryPath = kOpticPakDir + "/opticpak_anchored_reentry_ema_bf16.safetensors";
const std::string kTwinHeadsPath = kOpticPakDir + "/vision_twin_heads.safetensors";
const std::string kVisionMediaDir = "/home/hornung/AI/MegaSlot/nefon/tests/vision/media";

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return {};
    const auto sz = f.tellg();
    if (sz <= 0) return {};
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    return buf;
}

std::string encode_base64(const uint8_t* data, size_t len) {
    static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (size_t i = 0; i < len; i += 3u) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kAlpha[(v >> 18) & 63u]);
        out.push_back(kAlpha[(v >> 12) & 63u]);
        out.push_back((i + 1u < len) ? kAlpha[(v >> 6) & 63u] : '=');
        out.push_back((i + 2u < len) ? kAlpha[v & 63u] : '=');
    }
    return out;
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

// ============================================================================
// Suite 1: Real On-Disk Safetensors (276 + 3 + 5 tensors) & mmap Weight Store
// ============================================================================
void test_real_weight_store() {
    CHECK(std::filesystem::exists(kMmprojPath), "real vision_mmproj_ema_bf16.safetensors must exist");
    CHECK(std::filesystem::exists(kReentryPath), "real opticpak_anchored_reentry_ema_bf16.safetensors must exist");
    CHECK(std::filesystem::exists(kTwinHeadsPath), "real vision_twin_heads.safetensors must exist");

    op::OpticPakRuntimeConfig cfg;
    cfg.mmproj_path = kMmprojPath;
    cfg.reentry_path = kReentryPath;
    cfg.twin_heads_path = kTwinHeadsPath;
    cfg.max_image_size = 756u;
    cfg.enable_reentry = true;
    cfg.require_exact_filesize = true;

    op::OpticPakRuntime rt;
    const auto t0 = std::chrono::steady_clock::now();
    const op::LoadResult lr = rt.init(cfg);
    const auto t1 = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(lr.ok, lr.error.c_str());
    if (!lr.ok) return;

    CHECK(rt.is_ready(), "OpticPakRuntime must be ready");
    CHECK(rt.has_reentry(), "AnchoredReEntry must be loaded");
    CHECK(rt.has_twin_heads(), "TwinHeads must be loaded");
    CHECK(rt.permanent_vram_bytes() == 0ULL, "permanent VRAM must be strictly 0 bytes");

    const auto st = rt.status();
    CHECK(st.ready && st.reentry_loaded && st.reentry_enabled && st.twin_heads_loaded,
          "status snapshot flags must all be true");
    CHECK(st.permanent_vram_bytes == 0ULL, "status.permanent_vram_bytes must be 0");
    CHECK(st.host_mapped_bytes == op::kVitExpectedFileSize,
          "host_mapped_bytes must equal 3,339,268,144 B");
    CHECK(st.trained_steps == 174ULL, "trained_steps must be 174");
    CHECK(st.format == "nemochonk_vision_mmproj_v1", "format tag must match");
    CHECK(!st.projector_hash.is_zero(), "projector_hash must be non-zero");

    // Verify 100% of all 30 layers' sub-chunk pointers and intra-layer offsets.
    const auto& store = rt.weights();
    const auto& mf = store.manifest();
    CHECK(mf.total_tensor_count() == 276ULL, "manifest must validate 276/276 tensors");
    CHECK(mf.non_layer_bytes() == op::kVitNonLayerBytesBf16, "non-layer bytes must match 67,428,352 B");

    bool all_layer_ptrs_valid = true;
    bool sample_bf16_finite = true;
    for (uint32_t l = 0; l < op::kNumVitLayers; ++l) {
        const uint8_t* lp = store.layer_ptr(l);
        const uint8_t* ap = store.layer_attn_ptr(l);
        const uint8_t* fp = store.layer_ffn_ptr(l);
        if (!lp || ap != lp || fp != lp + op::kVitLayerAttnChunkBytes) {
            all_layer_ptrs_valid = false;
            break;
        }
        // Spot-check first & last BF16 element of every layer directly via mmap.
        uint16_t b_first = 0, b_last = 0;
        std::memcpy(&b_first, lp, 2);
        std::memcpy(&b_last, lp + op::kVitLayerBytesBf16 - 2, 2);
        if (!op::bf16_is_finite(b_first) || !op::bf16_is_finite(b_last)) {
            sample_bf16_finite = false;
        }
    }
    CHECK(all_layer_ptrs_valid, "all 30 layer_ptr / layer_attn_ptr / layer_ffn_ptr pointers must be exact");
    CHECK(sample_bf16_finite, "sampled mmap BF16 weights across all 30 layers must be finite");

    // Verify deterministic projector_hash across independent opens.
    op::OpticPakRuntime rt2;
    CHECK(rt2.init(cfg).ok, "second independent runtime open must succeed");
    CHECK(rt2.projector_hash() == rt.projector_hash(), "projector_hash must be deterministic");

    // Without reentry_path, projector_hash must differ (prefix-cache safety!).
    op::OpticPakRuntimeConfig cfg_no_re = cfg;
    cfg_no_re.reentry_path.clear();
    op::OpticPakRuntime rt3;
    CHECK(rt3.init(cfg_no_re).ok, "runtime open without reentry must succeed");
    CHECK(rt3.projector_hash() != rt.projector_hash(),
          "projector_hash must change when reentry checkpoint is toggled");

    // With reentry_path loaded but enable_reentry=false or alpha changed, projector_hash must also differ!
    op::OpticPakRuntimeConfig cfg_re_off = cfg;
    cfg_re_off.enable_reentry = false;
    op::OpticPakRuntime rt4;
    CHECK(rt4.init(cfg_re_off).ok, "runtime open with enable_reentry=false must succeed");
    CHECK(rt4.projector_hash() != rt.projector_hash(),
          "projector_hash must change when enable_reentry is disabled");
    CHECK(rt4.status().projector_hash == rt4.projector_hash(),
          "status().projector_hash must equal runtime projector_hash()");

    op::OpticPakRuntimeConfig cfg_re_half = cfg;
    cfg_re_half.reentry_alpha = 0.5f;
    op::OpticPakRuntime rt5;
    CHECK(rt5.init(cfg_re_half).ok, "runtime open with alpha=0.5 must succeed");
    CHECK(rt5.projector_hash() != rt.projector_hash(),
          "projector_hash must change when reentry_alpha changes");

    std::printf("[SUITE 1] Real 276+3+5 safetensors mmap init in %.2f ms (0 B VRAM, %.2f GiB DDR5 mmap, hash=%016llx%016llx)\n",
                init_ms,
                static_cast<double>(st.host_mapped_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(st.projector_hash.hi),
                static_cast<unsigned long long>(st.projector_hash.lo));
}

// ============================================================================
// Suite 2: Real C-2b AnchoredReEntry (RMSNorm(h_final - mu, 1e-12) + h_mid)
// ============================================================================
void test_c2b_anchored_reentry_parity() {
    op::OpticPakReentryWeights w;
    const auto lr = op::load_reentry_safetensors(kReentryPath, w);
    CHECK(lr.ok, lr.error.c_str());
    if (!lr.ok) return;

    // Verify up.weight is genuinely trained (non-zero L2 norm).
    double up_l2 = 0.0;
    for (float v : w.up_f32) up_l2 += static_cast<double>(v) * v;
    up_l2 = std::sqrt(up_l2);
    CHECK(std::isfinite(up_l2) && up_l2 > 1.0, "real C-2b EMA up.weight must be trained (L2 > 1.0)");

    constexpr size_t kToks = 3u;
    const size_t H = w.hidden_dim;
    const size_t R = w.rank;
    const std::vector<float> h_mid = det_vec(kToks * H, 2.0f, 101u);
    const std::vector<float> h_final = det_vec(kToks * H, 3.5f, 202u);

    // alpha == 0.0 must equal h_mid bit-for-bit.
    std::vector<float> out_a0(kToks * H, -99.0f);
    CHECK(op::apply_anchored_reentry_c2b(w, h_mid.data(), h_final.data(), out_a0.data(), kToks, 0.0f),
          "reentry_c2b alpha=0 must succeed");
    CHECK(out_a0 == h_mid, "reentry_c2b alpha=0 must return exact h_mid");

    // alpha == 1.0 parity against independent FP64 reference.
    std::vector<float> out_a1(kToks * H, 0.0f);
    CHECK(op::apply_anchored_reentry_c2b(w, h_mid.data(), h_final.data(), out_a1.data(), kToks, 1.0f),
          "reentry_c2b alpha=1 must succeed");

    double max_err = 0.0;
    double max_delta = 0.0;
    for (size_t t = 0; t < kToks; ++t) {
        std::vector<double> diff(H);
        double ss = 0.0;
        for (size_t j = 0; j < H; ++j) {
            diff[j] = static_cast<double>(h_final[t * H + j]) - static_cast<double>(w.mu_f32[j]);
            ss += diff[j] * diff[j];
        }
        const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(H) + 1e-12);
        std::vector<double> z(R, 0.0);
        for (size_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (size_t j = 0; j < H; ++j) {
                acc += static_cast<double>(w.down_f32[r * H + j]) * (diff[j] * inv_rms);
            }
            z[r] = acc;
        }
        for (size_t i = 0; i < H; ++i) {
            double d = 0.0;
            for (size_t r = 0; r < R; ++r) d += static_cast<double>(w.up_f32[i * R + r]) * z[r];
            const double ref = static_cast<double>(h_mid[t * H + i]) + d;
            max_err = std::max(max_err, std::fabs(static_cast<double>(out_a1[t * H + i]) - ref));
            max_delta = std::max(max_delta, std::fabs(d));
        }
    }
    CHECK(max_err < 1e-5, "reentry_c2b must match independent FP64 reference (< 1e-5)");
    CHECK(max_delta > 1e-3, "reentry_c2b delta on real weights must be non-trivial");

    // In-place aliasing safety: h_out == h_mid and h_out == h_final.
    std::vector<float> alias_mid = h_mid;
    std::vector<float> alias_fin = h_final;
    CHECK(op::apply_anchored_reentry_c2b(w, alias_mid.data(), h_final.data(), alias_mid.data(), kToks, 1.0f),
          "in-place h_out==h_mid must succeed");
    CHECK(alias_mid == out_a1, "in-place h_out==h_mid must match out-of-place bit-for-bit");
    CHECK(op::apply_anchored_reentry_c2b(w, h_mid.data(), alias_fin.data(), alias_fin.data(), kToks, 1.0f),
          "in-place h_out==h_final must succeed");
    CHECK(alias_fin == out_a1, "in-place h_out==h_final must match out-of-place bit-for-bit");

    // W_up == 0 must be an exact no-op (training init invariant).
    op::OpticPakReentryWeights w_zero_up = w;
    std::fill(w_zero_up.up_f32.begin(), w_zero_up.up_f32.end(), 0.0f);
    std::vector<float> out_z(kToks * H, 0.0f);
    CHECK(op::apply_anchored_reentry_c2b(w_zero_up, h_mid.data(), h_final.data(), out_z.data(), kToks, 1.0f),
          "W_up=0 init must succeed");
    CHECK(out_z == h_mid, "W_up=0 must be an exact no-op returning h_mid");

    // NaN fail-closed check.
    std::vector<float> bad_fin = h_final;
    bad_fin[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!op::apply_anchored_reentry_c2b(w, h_mid.data(), bad_fin.data(), out_z.data(), kToks, 1.0f),
          "NaN input must fail closed");

    std::printf("[SUITE 2] Real C-2b AnchoredReEntry parity PASS (up_l2=%.4f, max_err=%.2e, max_delta=%.4f)\n",
                up_l2, max_err, max_delta);
}

// ============================================================================
// Suite 3: Real vision_twin_heads.safetensors (5 F32 tensors) Parity & Guard
// ============================================================================
void test_real_twin_heads() {
    op::OpticPakTwinHeads th;
    const auto lr = op::load_twin_heads_safetensors(kTwinHeadsPath, th);
    CHECK(lr.ok, lr.error.c_str());
    if (!lr.ok) return;

    CHECK(th.loaded && th.is_active(), "twin_heads must be active");
    CHECK(th.format == "opticpak_twin_heads_v1", "twin_heads format mismatch");
    CHECK(th.trained_steps == 174ULL, "twin_heads trained_steps must be 174");
    CHECK(th.payload_bytes_f32() == 1575428u, "twin_heads F32 payload must be 1,575,428 B");
    CHECK(th.trunk_weight.size() == 128u * 3072u, "trunk.weight shape [128, 3072]");
    CHECK(th.trunk_bias.size() == 128u, "trunk.bias shape [128]");
    CHECK(th.score_weight.size() == 128u, "score.weight shape [1, 128]");
    CHECK(th.score_bias.size() == 1u, "score.bias shape [1]");
    CHECK(th.view.size() == 3u * 128u, "view shape [3, 128]");

    constexpr size_t kToks = 4u;
    const std::vector<float> z = det_vec(kToks * 3072u, 1.2f, 303u);
    std::vector<float> logits;
    CHECK(op::run_twin_heads_defect_logits_f32(th, z.data(), kToks, logits),
          "run_twin_heads_defect_logits_f32 must succeed");
    CHECK(logits.size() == kToks, "defect logits count must equal n_tokens");

    // Independent FP64 parity check.
    double max_err = 0.0;
    for (size_t t = 0; t < kToks; ++t) {
        const float* zt = z.data() + t * 3072u;
        double mean = 0.0;
        for (size_t i = 0; i < 3072u; ++i) mean += zt[i];
        mean /= 3072.0;
        double var = 0.0;
        for (size_t i = 0; i < 3072u; ++i) {
            const double d = zt[i] - mean;
            var += d * d;
        }
        const double inv_std = 1.0 / std::sqrt(var / 3072.0 + 1e-5);
        double score = th.score_bias[0];
        for (size_t o = 0; o < 128u; ++o) {
            double acc = th.trunk_bias[o];
            for (size_t i = 0; i < 3072u; ++i) {
                acc += static_cast<double>(th.trunk_weight[o * 3072u + i]) * ((zt[i] - mean) * inv_std);
            }
            const double h = 0.5 * acc * (1.0 + std::erf(acc * 0.7071067811865475));
            score += static_cast<double>(th.score_weight[o]) * h;
        }
        max_err = std::max(max_err, std::fabs(static_cast<double>(logits[t]) - score));
        CHECK(std::isfinite(logits[t]), "defect logit must be finite");
    }
    CHECK(max_err < 1e-5, "twin_heads defect logits must match FP64 reference (< 1e-5)");

    // Fail-closed corruption checks on raw file bytes.
    std::vector<uint8_t> raw = read_file_bytes(kTwinHeadsPath);
    CHECK(raw.size() == op::kTwinHeadsExpectedBytes, "twin_heads file size must be 1,575,868 B");
    {
        std::vector<uint8_t> trunc(raw.begin(), raw.end() - 4);
        op::OpticPakTwinHeads bad;
        CHECK(!op::load_twin_heads_from_bytes(trunc.data(), trunc.size(), bad).ok,
              "truncated twin_heads must fail closed");
    }
    {
        std::vector<uint8_t> nan_buf = raw;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(nan_buf.data() + nan_buf.size() - 4u, &qnan, 4u);
        op::OpticPakTwinHeads bad;
        CHECK(!op::load_twin_heads_from_bytes(nan_buf.data(), nan_buf.size(), bad).ok,
              "NaN in twin_heads must fail closed");
    }
    std::printf("[SUITE 3] Real vision_twin_heads (5 F32 tensors) PASS (max_err=%.2e, logit0=%.5f)\n",
                max_err, logits[0]);
}

// ============================================================================
// Suite 4: Staging Budget, Aliasing Non-Overlap, Borrowed Arena & Latency [C]
// ============================================================================
void test_staging_budget_and_aliasing() {
    struct Case { uint32_t h, w, max_s; };
    const Case cases[] = {
        {756u, 756u, 756u},
        {720u, 1280u, 756u},   // Playwright default 1280x720 screenshot
        {1080u, 1920u, 756u},  // FullHD screenshot
        {1120u, 1120u, 1120u}, // High-res C-2b training ceiling
        {1540u, 1540u, 1540u}, // params.json hard cap
    };

    // RX 7900 XTX idle arena scratch pools:
    //   [d_shared_big_, d_scratch_bf16_end) = 96.00 + 117.07 = 213.07 MiB
    //   [d_mixed_ .. d_sublayer_y_]         = 4 * 2048 * 3072 * 4 B = 96.00 MiB
    constexpr uint64_t kXtxWeightPool = static_cast<uint64_t>(213ULL << 20);
    constexpr uint64_t kXtxActPool    = static_cast<uint64_t>(96ULL << 20);

    for (const auto& tc : cases) {
        op::AspectResizePlan plan;
        CHECK(op::compute_aspect_preserving_plan(tc.h, tc.w, tc.max_s, plan), "resize plan must succeed");
        const uint32_t N = plan.num_patches();
        const uint32_t M = plan.num_img_tokens();

        for (bool reentry : {false, true}) {
            for (auto mode : {op::StreamStagingMode::FullLayerPingPong,
                              op::StreamStagingMode::SubLayerPingPong,
                              op::StreamStagingMode::SingleSlotSync}) {
                const auto b = op::plan_opticpak_staging(
                    N, M, reentry, mode, kXtxWeightPool, kXtxActPool);
                CHECK(b.act.valid, "activation layout must be valid");
                CHECK(b.permanent_vram_bytes == 0ULL, "permanent VRAM must always be 0");

                // Verify strict ordering & non-overlap of base activation spans.
                const auto& lay = b.act;
                const uint64_t tok_h = op::align_up_256(static_cast<uint64_t>(N) * op::kHiddenDim * 2ULL);
                CHECK(lay.off_x == 0ULL, "off_x starts at 0");
                CHECK(lay.off_h_mid >= lay.off_x + tok_h, "h_mid does not overlap x");
                CHECK(lay.off_norm >= lay.off_h_mid + (reentry ? tok_h : 0ULL), "norm does not overlap h_mid");
                CHECK(lay.off_q >= lay.off_norm + tok_h, "q does not overlap norm");
                CHECK(lay.off_k == lay.off_q + tok_h && lay.off_v == lay.off_k + tok_h, "q/k/v contiguous");
                CHECK(lay.off_rope_cos >= lay.off_q + lay.qkv_region_bytes, "rope_cos after qkv_region");
                CHECK(lay.off_rope_sin > lay.off_rope_cos, "rope_sin after rope_cos");
                CHECK(lay.off_coords > lay.off_rope_sin, "coords after rope_sin");
                CHECK(lay.total_bytes >= lay.off_reentry_z, "total_bytes covers reentry_z");

                // Verify aliased phases fit strictly inside their host spans:
                // 1) PatchConv input fits in qkv_region
                CHECK(static_cast<uint64_t>(N) * op::kPatchConvInFeatures * 2ULL <= lay.qkv_region_bytes,
                      "patches_bf16 must fit in qkv_region");
                // 2) FFN tile pair (gate + up) fits in qkv_region
                CHECK(lay.ffn_tile_bytes <= lay.qkv_region_bytes, "FFN gate+up tile must fit in qkv_region");
                // 3) Projector: out_fp16 + adapter_hid + unfolded_tile fits in qkv_region
                CHECK(lay.out_fp16_bytes + lay.adapter_hid_bytes + lay.unfolded_tile_bytes <= lay.qkv_region_bytes,
                      "projector buffers must fit in qkv_region without overlap");
                // 4) Adapter w_out BF16 output [M, 3072] fits strictly inside d_norm [N, 2048]
                CHECK(static_cast<uint64_t>(M) * op::kTextHiddenDim * 2ULL <= tok_h,
                      "adapter w_out BF16 must fit inside d_norm");
                // 5) Projector weights (62.0 MiB) fit inside a single weight slot (>= 72.0 MiB)
                CHECK(op::kVitProjectorBytesBf16 <= b.weight_slot_bytes,
                      "projector weights must fit in 1 weight slot");
            }
        }
    }

    // Verify 756x756 borrowed-arena fit & exact latency envelope [C].
    const auto b756_single = op::plan_opticpak_staging(
        2916u, 729u, false, op::StreamStagingMode::Auto, kXtxWeightPool, kXtxActPool);
    const auto b756_reentry = op::plan_opticpak_staging(
        2916u, 729u, true, op::StreamStagingMode::Auto, kXtxWeightPool, kXtxActPool);
    const auto b756_sub = op::plan_opticpak_staging(
        2916u, 729u, true, op::StreamStagingMode::SubLayerPingPong, 160ULL << 20, kXtxActPool);

    CHECK(b756_single.mode == op::StreamStagingMode::FullLayerPingPong, "Auto selects FullLayerPingPong on XTX");
    CHECK(b756_single.fits_borrowed_arena, "756x756 single-pass MUST fit inside idle XTX arena (0 B alloc!)");
    CHECK(b756_reentry.fits_borrowed_arena, "756x756 anchored-reentry MUST fit inside idle XTX arena (0 B alloc!)");
    CHECK(b756_sub.weight_pool_bytes == op::kVitSubLayerPingPong, "SubLayerPingPong = 144.01 MiB");
    CHECK(b756_sub.fits_borrowed_arena, "SubLayerPingPong fits inside 160 MiB tight weight pool");
    CHECK(b756_single.est_overlapped_ms_xtx > 150.0 && b756_single.est_overlapped_ms_xtx < 280.0,
          "756x756 single-pass overlapped latency must sit in 150-280 ms envelope");
    CHECK(b756_reentry.est_overlapped_ms_xtx > 200.0 && b756_reentry.est_overlapped_ms_xtx < 340.0,
          "756x756 anchored-reentry overlapped latency must sit in 200-340 ms envelope");

    std::printf("[SUITE 4] 756x756 Budget [C]:\n"
                "  Single-pass (30L): weights=%.2f MiB + act=%.2f MiB = %.2f MiB transient (0 B perm), "
                "H2D=%.1f ms, compute=%.1f ms, overlapped=%.1f ms, borrowed_arena=%s\n"
                "  ReEntry     (38L): weights=%.2f MiB + act=%.2f MiB = %.2f MiB transient (0 B perm), "
                "H2D=%.1f ms, compute=%.1f ms, overlapped=%.1f ms, borrowed_arena=%s\n"
                "  SubLayer    (38L): weights=%.2f MiB + act=%.2f MiB = %.2f MiB transient (0 B perm)\n",
                b756_single.weight_pool_bytes / 1048576.0, b756_single.act.total_bytes / 1048576.0,
                b756_single.total_transient_vram_bytes / 1048576.0,
                b756_single.est_h2d_ms_22gbps, b756_single.est_compute_ms_xtx, b756_single.est_overlapped_ms_xtx,
                b756_single.fits_borrowed_arena ? "YES" : "NO",
                b756_reentry.weight_pool_bytes / 1048576.0, b756_reentry.act.total_bytes / 1048576.0,
                b756_reentry.total_transient_vram_bytes / 1048576.0,
                b756_reentry.est_h2d_ms_22gbps, b756_reentry.est_compute_ms_xtx, b756_reentry.est_overlapped_ms_xtx,
                b756_reentry.fits_borrowed_arena ? "YES" : "NO",
                b756_sub.weight_pool_bytes / 1048576.0, b756_sub.act.total_bytes / 1048576.0,
                b756_sub.total_transient_vram_bytes / 1048576.0);
}

// ============================================================================
// Suite 5: Pure-C++20 PNG / Baseline-JPEG / BMP / PPM Decoders + Data URI
// ============================================================================
void test_image_decoders_on_real_fixtures() {
    // 1. Test real PNG, RGBA PNG, Gray PNG, 1600x900 screenshot PNG, JPEG, and BMP fixtures!
    const std::string png_files[] = {
        "shapes.png",
        "shapes_rgba.png",
        "shapes_gray.png",
        "blank_white.png",
        "tiny32_green.png",
        "smalltext_1600x900.png",
        "checker.png",
        "text_nefon.png",
    };

    op::RgbImage shapes_png, shapes_bmp, shapes_jpg;
    for (const auto& fn : png_files) {
        const std::string p = kVisionMediaDir + "/" + fn;
        const auto bytes = read_file_bytes(p);
        CHECK(!bytes.empty(), ("fixture must exist: " + fn).c_str());
        if (bytes.empty()) continue;

        op::ImageHeaderInfo info;
        CHECK(op::sniff_image_header(bytes.data(), bytes.size(), info), ("sniff failed: " + fn).c_str());
        CHECK(info.format == op::ImageFormat::Png, ("expected PNG format: " + fn).c_str());

        op::RgbImage img;
        std::string err;
        const bool ok = op::decode_image_bytes_to_rgb24(bytes.data(), bytes.size(), img, err);
        CHECK(ok, (fn + " decode failed: " + err).c_str());
        if (ok) {
            CHECK(img.width == info.width && img.height == info.height,
                  ("decoded dims mismatch header: " + fn).c_str());
            if (fn == "shapes.png") shapes_png = img;
            if (fn == "blank_white.png") {
                bool all_white = true;
                for (uint8_t px : img.rgb) {
                    if (px < 250u) { all_white = false; break; }
                }
                CHECK(all_white, "blank_white.png must decode to near-255 white");
            }
            if (fn == "tiny32_green.png") {
                CHECK(img.width == 32u && img.height == 32u, "tiny32_green.png must be 32x32");
                bool exact_green = true;
                for (size_t i = 0; i < img.rgb.size(); i += 3u) {
                    if (img.rgb[i] != 20u || img.rgb[i + 1u] != 160u || img.rgb[i + 2u] != 60u) {
                        exact_green = false;
                        break;
                    }
                }
                CHECK(exact_green, "tiny32_green.png must decode exact RGB (20, 160, 60) across all 1024 pixels");
            }
            if (fn == "smalltext_1600x900.png") {
                CHECK(img.width == 1600u && img.height == 900u, "smalltext_1600x900 must be 1600x900");
            }
        }
    }

    // 2. Real BMP + real JPEG fixtures + cross-format pixel parity vs shapes.png!
    {
        const auto bmp_bytes = read_file_bytes(kVisionMediaDir + "/shapes.bmp");
        CHECK(!bmp_bytes.empty(), "shapes.bmp fixture must exist");
        std::string err;
        CHECK(op::decode_image_bytes_to_rgb24(bmp_bytes.data(), bmp_bytes.size(), shapes_bmp, err),
              ("shapes.bmp decode failed: " + err).c_str());
        CHECK(shapes_bmp.width == shapes_png.width && shapes_bmp.height == shapes_png.height,
              "shapes.bmp and shapes.png dimensions must match");
        CHECK(shapes_bmp.rgb == shapes_png.rgb,
              "shapes.bmp and shapes.png decoded RGB24 must match pixel-for-pixel!");
    }
    for (const char* jfn : {"shapes.jpg", "text_wide.jpg"}) {
        const auto jpg_bytes = read_file_bytes(kVisionMediaDir + "/" + jfn);
        CHECK(!jpg_bytes.empty(), (std::string("JPEG fixture must exist: ") + jfn).c_str());
        op::ImageHeaderInfo info;
        CHECK(op::sniff_image_header(jpg_bytes.data(), jpg_bytes.size(), info) &&
              info.format == op::ImageFormat::Jpeg,
              "JPEG sniff must succeed");
        op::RgbImage jimg;
        std::string err;
        const bool ok = op::decode_image_bytes_to_rgb24(jpg_bytes.data(), jpg_bytes.size(), jimg, err);
        CHECK(ok, (std::string(jfn) + " decode failed: " + err).c_str());
        if (ok) {
            CHECK(jimg.width == info.width && jimg.height == info.height, "JPEG decoded dims match SOF0");
            if (std::string(jfn) == "shapes.jpg") shapes_jpg = jimg;
        }
    }
    if (!shapes_jpg.empty() && shapes_jpg.width == shapes_png.width && shapes_jpg.height == shapes_png.height) {
        double mad = 0.0;
        for (size_t i = 0; i < shapes_png.rgb.size(); ++i) {
            mad += std::fabs(static_cast<double>(shapes_png.rgb[i]) - static_cast<double>(shapes_jpg.rgb[i]));
        }
        mad /= static_cast<double>(shapes_png.rgb.size());
        CHECK(mad < 8.0, "shapes.jpg vs shapes.png mean absolute pixel diff must be < 8/255");
        std::printf("[SUITE 5] Real PNG/BMP exact match + real JPEG parity PASS (shapes.jpg vs .png MAD=%.2f/255)\n", mad);
    }

    // 3. Synthetic PPM (P6) + Base64 data: URI roundtrip + Fail-closed rejections.
    {
        std::string ppm = "P6\n# comment\n2 2\n255\n";
        const uint8_t px[12] = {255,0,0, 0,255,0, 0,0,255, 128,128,128};
        ppm.append(reinterpret_cast<const char*>(px), 12);
        op::RgbImage img;
        std::string err;
        CHECK(op::decode_image_bytes_to_rgb24(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), img, err),
              "P6 PPM decode must succeed");
        CHECK(img.width == 2u && img.height == 2u && std::memcmp(img.rgb.data(), px, 12) == 0,
              "P6 PPM pixels must match exactly");
    }
    {
        const auto png_bytes = read_file_bytes(kVisionMediaDir + "/tiny32_green.png");
        const std::string uri = "data:image/png;base64," + encode_base64(png_bytes.data(), png_bytes.size());
        std::string mime, err;
        std::vector<uint8_t> decoded;
        CHECK(op::parse_image_data_uri(uri, mime, decoded, err), "data URI parse must succeed");
        CHECK(mime == "image/png" && decoded == png_bytes, "data URI base64 roundtrip must be exact");

        std::string bad_mime, bad_err;
        std::vector<uint8_t> bad_out;
        CHECK(!op::parse_image_data_uri("https://evil.invalid/a.png", bad_mime, bad_out, bad_err),
              "non-data URI must fail closed");
        CHECK(!op::parse_image_data_uri("data:image/png,notbase64", bad_mime, bad_out, bad_err),
              "non-base64 data URI must fail closed");

        const uint8_t junk[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        op::RgbImage bad_img;
        CHECK(!op::decode_image_bytes_to_rgb24(junk, sizeof(junk), bad_img, bad_err),
              "corrupt image bytes must fail closed");
    }
}

// ============================================================================
// Suite 6: Aspect-Preserving Resize, Bicubic + CLIP Norm, Patchify & Tokens
// ============================================================================
void test_preprocess_and_tokens() {
    auto check_plan = [](uint32_t sh, uint32_t sw, uint32_t max_s,
                         uint32_t eh, uint32_t ew, uint32_t emh, uint32_t emw) {
        op::AspectResizePlan p;
        CHECK(op::compute_aspect_preserving_plan(sh, sw, max_s, p), "compute_aspect_preserving_plan");
        CHECK(p.dst_height == eh && p.dst_width == ew, "dst_height/dst_width must match vision_mmproj.py");
        CHECK(p.merged_h == emh && p.merged_w == emw, "merged_h/merged_w must match vision_mmproj.py");
    };
    check_plan(756, 756, 756, 756, 756, 27, 27);
    check_plan(720, 1280, 756, 420, 756, 15, 27);
    check_plan(1080, 1920, 756, 420, 756, 15, 27);
    check_plan(1000, 500, 756, 756, 392, 27, 14);
    check_plan(100, 100, 756, 112, 112, 4, 4);
    check_plan(2000, 3000, 1120, 756, 1120, 27, 40);

    // Constant color RGB image (128, 64, 255) -> resize from 1280x720 to 756x420 -> check exact CLIP values!
    op::RgbImage img;
    img.width = 640u;
    img.height = 360u;
    img.rgb.resize(static_cast<size_t>(img.width) * img.height * 3u);
    for (size_t i = 0; i < img.rgb.size(); i += 3u) {
        img.rgb[i + 0u] = 128u;
        img.rgb[i + 1u] = 64u;
        img.rgb[i + 2u] = 255u;
    }
    op::PreprocessedPatches prep;
    std::string err;
    CHECK(op::preprocess_rgb24_to_patches(img, 756u, prep, err, true), err.c_str());
    CHECK(prep.plan.dst_width == 644u && prep.plan.dst_height == 364u, "640x360 snaps to 644x364 (28-aligned)");
    CHECK(prep.patches_bf16.size() == static_cast<size_t>(prep.plan.num_patches()) * 588u,
          "patches_bf16 must have [N_patches, 588] elements");
    CHECK(!prep.content_hash.is_zero(), "content_hash must be non-zero");

    const float exp_c[3] = {
        (128.0f / 255.0f - op::kPixtralImageMean[0]) / op::kPixtralImageStd[0],
        (64.0f  / 255.0f - op::kPixtralImageMean[1]) / op::kPixtralImageStd[1],
        (255.0f / 255.0f - op::kPixtralImageMean[2]) / op::kPixtralImageStd[2],
    };
    float max_norm_err = 0.0f;
    for (uint32_t c = 0; c < 3u; ++c) {
        const float got = op::bf16_to_f32(prep.patches_bf16[c * 196u + 50u]);
        max_norm_err = std::max(max_norm_err, std::fabs(got - exp_c[c]));
    }
    CHECK(max_norm_err < 0.02f, "bicubic + CLIP normalized constant patch must match analytical value within BF16 tolerance");

    // Verify exact 27x27 Tekken v15 placeholder tokens (729 [IMG] + 26 [IMG_BREAK] + 1 [IMG_END] = 756).
    const auto toks = op::build_pixtral_image_tokens(27u, 27u);
    CHECK(toks.size() == 756u, "27x27 image must emit 756 total tokens");
    size_t n_img = 0, n_brk = 0, n_end = 0;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i] == op::kTokImg) ++n_img;
        else if (toks[i] == op::kTokImgBreak) ++n_brk;
        else if (toks[i] == op::kTokImgEnd) ++n_end;
        const bool is_row_end = ((i + 1u) % 28u) == 0u;
        if (is_row_end) {
            CHECK(toks[i] == ((i + 1u == toks.size()) ? op::kTokImgEnd : op::kTokImgBreak),
                  "row terminator must be [IMG_BREAK] except final [IMG_END]");
        } else {
            CHECK(toks[i] == op::kTokImg, "non-terminator must be [IMG]=10");
        }
    }
    CHECK(n_img == 729u && n_brk == 26u && n_end == 1u, "exact 729/26/1 token counts for 756x756");

    // Also run decode_and_preprocess_bytes on real Playwright-like 1600x900 PNG!
    op::OpticPakRuntime rt;
    op::OpticPakRuntimeConfig cfg;
    cfg.mmproj_path = kMmprojPath;
    cfg.max_image_size = 756u;
    CHECK(rt.init(cfg).ok, "rt.init for real PNG preprocess");
    const auto ss_bytes = read_file_bytes(kVisionMediaDir + "/smalltext_1600x900.png");
    op::PreprocessedPatches ss_prep;
    uint32_t sw = 0, sh = 0;
    CHECK(rt.decode_and_preprocess_bytes(ss_bytes.data(), ss_bytes.size(), ss_prep, sw, sh, err),
          ("smalltext_1600x900 preprocess failed: " + err).c_str());
    CHECK(sw == 1600u && sh == 900u && ss_prep.plan.dst_width == 756u && ss_prep.plan.dst_height == 420u &&
          ss_prep.plan.num_img_tokens() == 405u,
          "1600x900 screenshot must resize to 756x420 -> 15x27 = 405 [IMG] tokens");
    std::printf("[SUITE 6] Preprocess + CLIP norm + Tekken tokens PASS (1600x900 -> %ux%u, %u patches -> %u [IMG] tokens)\n",
                ss_prep.plan.dst_width, ss_prep.plan.dst_height, ss_prep.plan.num_patches(), ss_prep.plan.num_img_tokens());
}

// ============================================================================
// Suite 7: Training-Exact Pixtral Forward & EmbedOverrideTable Contract Parity
// ============================================================================
void test_training_exact_pixtral_and_omni_contract() {
    // 1. Mistral-native Pixtral 2D axial RoPE invariants:
    //    - First half k in [0, 32) depends ONLY on row with freqs[0::2] = theta^(-4k/128)
    //    - Second half k in [32, 64) depends ONLY on col with freqs[1::2] = theta^(-(4*(k-32)+2)/128)
    //    - Complex adjacent-pair rotation (2k, 2k+1) preserves L2 norm & relative dot products
    std::vector<op::PatchCoord> coords = {
        {0u, 0u, 0u, 0.0f, false},
        {3u, 0u, 1u, 0.0f, false},
        {0u, 5u, 2u, 0.0f, false},
        {3u, 5u, 3u, 0.0f, false},
    };
    std::vector<float> cos_h, sin_h;
    CHECK(op::compute_pixtral_2d_rope_tables(coords.data(), coords.size(), 128u, 10000.0f, cos_h, sin_h),
          "2D RoPE table build must succeed");
    // Token 0 (0,0) and Token 2 (0,5) share row=0 -> k in [0,32) cos/sin must match identically.
    // Token 1 (3,0) and Token 3 (3,5) share row=3 -> k in [0,32) must match.
    // Token 2 (0,5) and Token 3 (3,5) share col=5 -> k in [32,64) must match.
    bool rope_axis_ok = true;
    for (uint32_t k = 0; k < 64u; ++k) {
        if (k < 32u) {
            if (cos_h[0 * 64 + k] != cos_h[2 * 64 + k] || cos_h[1 * 64 + k] != cos_h[3 * 64 + k] ||
                sin_h[0 * 64 + k] != sin_h[2 * 64 + k] || sin_h[1 * 64 + k] != sin_h[3 * 64 + k]) {
                rope_axis_ok = false;
            }
            const float expected_ang = 3.0f * std::pow(10000.0f, -static_cast<float>(4u * k) / 128.0f);
            if (std::fabs(cos_h[3 * 64 + k] - std::cos(expected_ang)) > 1e-6f ||
                std::fabs(sin_h[3 * 64 + k] - std::sin(expected_ang)) > 1e-6f) {
                rope_axis_ok = false;
            }
        } else {
            if (cos_h[2 * 64 + k] != cos_h[3 * 64 + k] || cos_h[0 * 64 + k] != cos_h[1 * 64 + k] ||
                sin_h[2 * 64 + k] != sin_h[3 * 64 + k] || sin_h[0 * 64 + k] != sin_h[1 * 64 + k]) {
                rope_axis_ok = false;
            }
            const uint32_t j = k - 32u;
            const float expected_ang = 5.0f * std::pow(10000.0f, -static_cast<float>(4u * j + 2u) / 128.0f);
            if (std::fabs(cos_h[3 * 64 + k] - std::cos(expected_ang)) > 1e-6f ||
                std::fabs(sin_h[3 * 64 + k] - std::sin(expected_ang)) > 1e-6f) {
                rope_axis_ok = false;
            }
        }
    }
    CHECK(rope_axis_ok, "Mistral-native 2D RoPE [0..31]=row freqs[0::2], [32..63]=col freqs[1::2]");

    // Odd half_dim edge case (head_dim=6, half=3, row_half=2): k=0,1 -> row (m=0,2), k=2 -> col (m=1).
    {
        std::vector<float> c6, s6;
        CHECK(op::compute_pixtral_2d_rope_tables(coords.data(), coords.size(), 6u, 10000.0f, c6, s6),
              "head_dim=6 RoPE table build must succeed");
        const float exp_r0 = 3.0f * std::pow(10000.0f, 0.0f);
        const float exp_r1 = 3.0f * std::pow(10000.0f, -4.0f / 6.0f);
        const float exp_c0 = 5.0f * std::pow(10000.0f, -2.0f / 6.0f);
        CHECK(std::fabs(c6[3 * 3 + 0] - std::cos(exp_r0)) < 1e-6f &&
              std::fabs(c6[3 * 3 + 1] - std::cos(exp_r1)) < 1e-6f &&
              std::fabs(c6[3 * 3 + 2] - std::cos(exp_c0)) < 1e-6f &&
              std::fabs(s6[3 * 3 + 2] - std::sin(exp_c0)) < 1e-6f,
              "head_dim=6 odd half_dim axis/freq split mismatch");
    }

    const std::vector<float> vec_orig = det_vec(128u, 1.5f, 404u);
    std::vector<float> vec = vec_orig;
    std::vector<float> vec_vit = vec_orig;
    double n0 = 0.0, n1 = 0.0;
    for (float v : vec) n0 += static_cast<double>(v) * v;
    op::apply_pixtral_2d_rope_head_f32(vec.data(), 128u, cos_h.data() + 3 * 64, sin_h.data() + 3 * 64);
    op::detail::apply_2d_rope_head_f32(vec_vit.data(), 128u, 3u, 5u, 10000.0f);
    for (float v : vec) n1 += static_cast<double>(v) * v;
    CHECK(std::fabs(n0 - n1) < 1e-4, "Mistral-native 2D RoPE must preserve vector L2 norm");
    float max_pair_err = 0.0f, max_vit_err = 0.0f;
    for (uint32_t k = 0; k < 64u; ++k) {
        const float x0 = vec_orig[2u * k];
        const float x1 = vec_orig[2u * k + 1u];
        const float c = cos_h[3 * 64 + k];
        const float s = sin_h[3 * 64 + k];
        max_pair_err = std::max(max_pair_err, std::fabs(vec[2u * k] - (x0 * c - x1 * s)));
        max_pair_err = std::max(max_pair_err, std::fabs(vec[2u * k + 1u] - (x0 * s + x1 * c)));
        max_vit_err = std::max(max_vit_err, std::fabs(vec[2u * k] - vec_vit[2u * k]));
        max_vit_err = std::max(max_vit_err, std::fabs(vec[2u * k + 1u] - vec_vit[2u * k + 1u]));
    }
    CHECK(max_pair_err < 1e-6f, "complex adjacent-pair rotation must match (x0+i*x1)*(c+i*s)");
    CHECK(max_vit_err < 1e-6f, "vit.hpp apply_2d_rope_head_f32 must match runtime.hpp 2D RoPE");

    // Relative-position dot-product invariance under 2D translation (dr=7, dc=11).
    {
        std::vector<op::PatchCoord> tcoords = {
            {2u, 3u, 0u, 0.0f, false}, {6u, 1u, 1u, 0.0f, false},
            {9u, 14u, 2u, 0.0f, false}, {13u, 12u, 3u, 0.0f, false},
        };
        std::vector<float> tc, ts;
        CHECK(op::compute_pixtral_2d_rope_tables(tcoords.data(), tcoords.size(), 128u, 10000.0f, tc, ts),
              "translation RoPE tables must succeed");
        const std::vector<float> q_base = det_vec(128u, 1.0f, 405u);
        const std::vector<float> k_base = det_vec(128u, 1.0f, 406u);
        auto q0 = q_base, k0 = k_base, q1 = q_base, k1 = k_base;
        op::apply_pixtral_2d_rope_head_f32(q0.data(), 128u, tc.data() + 0 * 64, ts.data() + 0 * 64);
        op::apply_pixtral_2d_rope_head_f32(k0.data(), 128u, tc.data() + 1 * 64, ts.data() + 1 * 64);
        op::apply_pixtral_2d_rope_head_f32(q1.data(), 128u, tc.data() + 2 * 64, ts.data() + 2 * 64);
        op::apply_pixtral_2d_rope_head_f32(k1.data(), 128u, tc.data() + 3 * 64, ts.data() + 3 * 64);
        double d0 = 0.0, d1 = 0.0;
        for (uint32_t i = 0; i < 128u; ++i) {
            d0 += static_cast<double>(q0[i]) * k0[i];
            d1 += static_cast<double>(q1[i]) * k1[i];
        }
        CHECK(std::fabs(d0 - d1) < 1e-4, "2D RoPE dot product must be translation-invariant");
    }

    // 2. PatchConv GEMM equivalence vs direct 2D Conv (stride=14, no bias) on tiny synthetic image!
    {
        constexpr uint32_t kH = 28u, kW = 28u, kP = 14u, kD = 8u;
        const std::vector<float> img_chw = det_vec(3u * kH * kW, 1.0f, 505u);
        const std::vector<float> conv_w = det_vec(kD * 3u * kP * kP, 0.2f, 506u);  // [D, 3, 14, 14]
        std::vector<float> direct(4u * kD, 0.0f);
        std::vector<float> gemm(4u * kD, 0.0f);
        for (uint32_t pr = 0; pr < 2u; ++pr) {
            for (uint32_t pc = 0; pc < 2u; ++pc) {
                const uint32_t pidx = pr * 2u + pc;
                std::vector<float> patch_row(3u * kP * kP, 0.0f);
                size_t k = 0;
                for (uint32_t c = 0; c < 3u; ++c) {
                    for (uint32_t dy = 0; dy < kP; ++dy) {
                        for (uint32_t dx = 0; dx < kP; ++dx) {
                            patch_row[k++] = img_chw[(c * kH + pr * kP + dy) * kW + pc * kP + dx];
                        }
                    }
                }
                for (uint32_t o = 0; o < kD; ++o) {
                    double acc_d = 0.0;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t dy = 0; dy < kP; ++dy) {
                            for (uint32_t dx = 0; dx < kP; ++dx) {
                                const float wv = conv_w[((o * 3u + c) * kP + dy) * kP + dx];
                                const float iv = img_chw[(c * kH + pr * kP + dy) * kW + pc * kP + dx];
                                acc_d += static_cast<double>(wv) * iv;
                            }
                        }
                    }
                    direct[pidx * kD + o] = static_cast<float>(acc_d);
                }
                op::detail::matvec_f32(conv_w.data(), patch_row.data(), gemm.data() + pidx * kD, kD, 3u * kP * kP);
            }
        }
        float max_conv_diff = 0.0f;
        for (size_t i = 0; i < direct.size(); ++i) {
            max_conv_diff = std::max(max_conv_diff, std::fabs(direct[i] - gemm[i]));
        }
        CHECK(max_conv_diff < 1e-6f, "patch_conv GEMM must match direct 2D Conv bit-for-bit (< 1e-6)");
    }

    // 3. Tiny-dim full Pixtral block + C-2b AnchoredReEntry + exact Projector (pre_norm BEFORE unfold merger).
    {
        op::VitRefConfig cfg;
        cfg.hidden_dim = 16u;
        cfg.intermediate_dim = 32u;
        cfg.num_heads = 4u;
        cfg.head_dim = 4u;
        cfg.spatial_merge_size = 2u;
        cfg.adapter_hidden_dim = 24u;
        cfg.rope_theta = 10000.0f;
        cfg.rms_eps = 1e-5f;
        cfg.gelu_tanh_approx = true;

        op::VitBlockWeightsF32 bw;
        bw.attn_norm.assign(16u, 1.0f);
        bw.ffn_norm.assign(16u, 1.0f);
        bw.wq = det_vec(16u * 16u, 0.15f, 1u);
        bw.wk = det_vec(16u * 16u, 0.15f, 2u);
        bw.wv = det_vec(16u * 16u, 0.15f, 3u);
        bw.wo = det_vec(16u * 16u, 0.15f, 4u);
        bw.w1 = det_vec(32u * 16u, 0.12f, 5u);
        bw.w2 = det_vec(16u * 32u, 0.12f, 6u);
        bw.w3 = det_vec(32u * 16u, 0.12f, 7u);

        constexpr uint32_t kG = 4u;
        std::vector<op::PatchCoord> gcoords(kG * kG);
        for (uint32_t r = 0; r < kG; ++r)
            for (uint32_t c = 0; c < kG; ++c)
                gcoords[r * kG + c] = {r, c, r * kG + c, 0.0f, false};

        const std::vector<float> x0 = det_vec(16u * 16u, 0.6f, 601u);
        std::vector<float> x1(16u * 16u, 0.0f);
        CHECK(op::run_pixtral_vit_block_cpu_ref(cfg, bw, x0.data(), gcoords.data(), 16u, x1.data()),
              "run_pixtral_vit_block_cpu_ref must succeed");

        op::ProjectorWeightsF32 proj;
        proj.merging_layer = det_vec(16u * 64u, 0.1f, 701u);
        proj.pre_mm_projector_norm = det_vec(16u, 1.0f, 702u);
        for (float& v : proj.pre_mm_projector_norm) v = 1.0f + 0.1f * v;
        proj.adapter_w_in = det_vec(24u * 16u, 0.15f, 703u);
        proj.adapter_w_out = det_vec(24u * 24u, 0.12f, 704u);

        std::vector<float> out_exact;
        uint32_t mh = 0, mw = 0;
        CHECK(op::run_pixtral_projector_cpu_ref(cfg, proj, x1.data(), kG, kG, out_exact, mh, mw),
              "run_pixtral_projector_cpu_ref must succeed");
        CHECK(mh == 2u && mw == 2u && out_exact.size() == 4u * 24u, "projector output [4, 24]");

        // Verify channel-major unfold order differs meaningfully from legacy spatial-major order.
        std::vector<float> out_legacy;
        uint32_t lmh = 0, lmw = 0;
        CHECK(op::run_patch_merger_projector_cpu_ref(cfg, proj, x1.data(), kG, kG, out_legacy, lmh, lmw),
              "legacy ref still succeeds");
        double diff_exact_vs_legacy = 0.0;
        for (size_t i = 0; i < out_exact.size(); ++i) {
            diff_exact_vs_legacy += std::fabs(out_exact[i] - out_legacy[i]);
        }
        CHECK(diff_exact_vs_legacy > 1e-2,
              "training-exact projector (pre_norm + channel-major F.unfold) must be distinct from legacy stub");
    }

    // 4. Verify OpticPakEncodedImage plugs cleanly into hf::nemochonk::omni::EmbedOverrideTable!
    {
        const uint32_t mh = 27u, mw = 27u;
        const auto img_toks = op::build_pixtral_image_tokens(mh, mw);  // 756 tokens (729 [IMG] + 26 BREAK + 1 END)

        std::vector<int64_t> prompt_ids = {1, 3};  // <s> [INST]
        const int32_t span_start = static_cast<int32_t>(prompt_ids.size());
        prompt_ids.insert(prompt_ids.end(), img_toks.begin(), img_toks.end());
        prompt_ids.push_back(4);  // [/INST]

        omni::EmbedOverrideTable tbl;
        tbl.hidden_dim = omni::kOmniHiddenDim;
        tbl.n_overrides = static_cast<int32_t>(mh * mw);  // 729
        tbl.owned_embeds_fp16.assign(static_cast<size_t>(tbl.n_overrides) * omni::kOmniHiddenDim, 0x3C00u);

        for (size_t i = 0; i < img_toks.size(); ++i) {
            if (img_toks[i] == op::kTokImg) {
                tbl.override_seq_pos.push_back(span_start + static_cast<int32_t>(i));
                tbl.override_phase.push_back(omni::kOmniPhaseVision);
            }
        }
        omni::MultimodalSpan sp;
        sp.modality = omni::OmniModality::VisionImage;
        sp.seq_start = span_start;
        sp.seq_len = static_cast<int32_t>(img_toks.size());
        sp.embed_offset = 0;
        sp.embed_count = tbl.n_overrides;
        sp.meta_index = 0;
        sp.lora_phase_id = omni::kOmniPhaseVision;
        tbl.spans.push_back(sp);

        omni::VisionSpanMeta vm;
        vm.seq_start = span_start;
        vm.seq_len = sp.seq_len;
        vm.embed_count = sp.embed_count;
        vm.grid_t = 1;
        vm.grid_h = static_cast<int32_t>(mh);
        vm.grid_w = static_cast<int32_t>(mw);
        vm.encoder_id = omni::kOmniEncoderPixtralFp16;
        vm.content_hash = hf::Hash128{0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL};
        vm.projector_hash = hf::Hash128{0xAABBCCDD11223344ULL, 0x556677889900AABBULL};
        tbl.vision_spans.push_back(vm);

        std::string verr;
        CHECK(tbl.validate(prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                           omni::kOmniTokImg, omni::kOmniTokAudio, &verr),
              ("EmbedOverrideTable::validate failed: " + verr).c_str());

        // Verify prefix-cache block digests are non-zero ONLY on blocks overlapping the image.
        const auto digests = omni::omni_block_digests(tbl, static_cast<int>(prompt_ids.size()));
        CHECK(digests.size() == 3u && !digests[0].is_zero() && !digests[1].is_zero() && !digests[2].is_zero(),
              "756-token image spanning blocks 0..2 must produce non-zero prefix block digests");
    }

    std::printf("[SUITE 7] Training-exact Pixtral RoPE/Conv/Projector & EmbedOverrideTable contract PASS\n");
}

// ============================================================================
// Suite 8 (OP-P1-1): Antialiased PIL.Image.BICUBIC (a=-0.5, support=2*max(1,scale))
//   1-px UI Font Hairline Preservation on 1080p & 4K -> 756x420 Downscaling!
// ============================================================================
void test_pil_bicubic_antialiased_ui_fonts() {
    // 1. Verify exact Pillow bicubic_filter (a = -0.5) mathematical knots & partition of unity.
    CHECK(std::fabs(op::detail::pil_bicubic_filter(0.0) - 1.0) < 1e-12, "pil_bicubic(0.0) == 1.0");
    CHECK(std::fabs(op::detail::pil_bicubic_filter(0.5) - 0.5625) < 1e-12, "pil_bicubic(0.5) == 9/16 (a=-0.5)");
    CHECK(std::fabs(op::detail::pil_bicubic_filter(1.0) - 0.0) < 1e-12, "pil_bicubic(1.0) == 0.0");
    CHECK(std::fabs(op::detail::pil_bicubic_filter(1.5) - (-0.0625)) < 1e-12, "pil_bicubic(1.5) == -1/16 (a=-0.5)");
    CHECK(std::fabs(op::detail::pil_bicubic_filter(2.0) - 0.0) < 1e-12, "pil_bicubic(2.0) == 0.0");
    CHECK(std::fabs(op::detail::pil_bicubic_filter(-0.5) - 0.5625) < 1e-12, "pil_bicubic symmetry");

    // Partition of unity across 4 integer-spaced offsets at arbitrary fractional phase t in (0,1).
    for (int step = 0; step < 10; ++step) {
        const double t = 0.05 + 0.09 * step;
        const double sum = op::detail::pil_bicubic_filter(t - 2.0) +
                           op::detail::pil_bicubic_filter(t - 1.0) +
                           op::detail::pil_bicubic_filter(t) +
                           op::detail::pil_bicubic_filter(t + 1.0);
        CHECK(std::fabs(sum - 1.0) < 1e-12, "Keys a=-0.5 cubic must satisfy exact partition of unity");
    }

    // 2. Verify scaled filter support widens cleanly on 1080p (2.54x) and 4K (5.08x) downscales.
    const auto coeffs_1080 = op::detail::precompute_pil_bicubic_coeffs(1920u, 756u);
    const auto coeffs_4k   = op::detail::precompute_pil_bicubic_coeffs(3840u, 756u);
    CHECK(coeffs_1080.max_ksize >= 11u && coeffs_1080.count[378] >= 10,
          "1920->756 antialiased bicubic must widen support beyond 4 taps (>=10 taps)");
    CHECK(coeffs_4k.max_ksize >= 21u && coeffs_4k.count[378] >= 20,
          "3840->756 antialiased bicubic must widen support beyond 4 taps (>=20 taps)");

    // 3. 1-px vertical & horizontal UI font hairline stress test on 4K (3840->756, 5.08x)
    //    and 1080p (1920->756, 2.54x): an un-antialiased 4-tap filter completely drops 1-px
    //    strokes falling in the dead gap between 4-tap windows at 5.08x! Antialiased Pillow
    //    bicubic MUST preserve a clearly visible dark stroke at EVERY single source pixel phase!
    const float white_r_norm = (1.0f - op::kPixtralImageMean[0]) / op::kPixtralImageStd[0];
    for (uint32_t src_w : {1920u, 3840u}) {
        const uint32_t src_h = 56u;  // 2 * merge_unit so vertical stays compact while horizontal scales 2.54x/5.08x
        bool all_phases_visible = true;
        double worst_drop = 1.0;
        // Sweep 20 consecutive source columns spanning > 3 full output-pixel periods.
        const uint32_t base_col = src_w / 2u;
        for (uint32_t delta = 0u; delta < 20u; ++delta) {
            op::RgbImage img;
            img.width = src_w;
            img.height = src_h;
            img.rgb.assign(static_cast<size_t>(src_w) * src_h * 3u, 255u);
            const uint32_t col = base_col + delta;
            for (uint32_t y = 0; y < src_h; ++y) {
                const size_t idx = (static_cast<size_t>(y) * src_w + col) * 3u;
                img.rgb[idx + 0u] = 0u;
                img.rgb[idx + 1u] = 0u;
                img.rgb[idx + 2u] = 0u;
            }
            op::PreprocessedPatches prep;
            std::string err;
            CHECK(op::preprocess_rgb24_to_patches(img, 756u, prep, err, true), err.c_str());
            CHECK(prep.plan.dst_width == 756u, "downscaled width must be 756");
            const size_t plane = static_cast<size_t>(prep.plan.dst_height) * prep.plan.dst_width;
            float min_r = white_r_norm;
            const uint32_t mid_y = prep.plan.dst_height / 2u;
            for (uint32_t x = 0; x < prep.plan.dst_width; ++x) {
                min_r = std::min(min_r, prep.normalized_chw_f32[static_cast<size_t>(mid_y) * prep.plan.dst_width + x]);
            }
            // Recover linear [0..1] intensity from CLIP-normalized value.
            const double min_luma = static_cast<double>(min_r) * op::kPixtralImageStd[0] + op::kPixtralImageMean[0];
            const double contrast_drop = 1.0 - min_luma;
            worst_drop = std::min(worst_drop, contrast_drop);
            if (contrast_drop < 0.08) {
                all_phases_visible = false;
            }
            (void)plane;
        }
        CHECK(all_phases_visible,
              "1-px black UI font stroke MUST NEVER vanish at any pixel phase on 1080p/4K -> 756 downscale");
        CHECK(worst_drop >= 0.08, "minimum 1-px stroke contrast drop must stay >= 0.08 across all phases");
    }

    // 4. Horizontal 1-px minus-sign hairline test on 2160px tall (4K vertical -> 420, 5.14x).
    {
        const uint32_t src_w = 56u;
        const uint32_t src_h = 2160u;
        bool all_h_phases_visible = true;
        for (uint32_t delta = 0u; delta < 16u; ++delta) {
            op::RgbImage img;
            img.width = src_w;
            img.height = src_h;
            img.rgb.assign(static_cast<size_t>(src_w) * src_h * 3u, 255u);
            const uint32_t row = 1080u + delta;
            for (uint32_t x = 0; x < src_w; ++x) {
                const size_t idx = (static_cast<size_t>(row) * src_w + x) * 3u;
                img.rgb[idx + 0u] = img.rgb[idx + 1u] = img.rgb[idx + 2u] = 0u;
            }
            op::PreprocessedPatches prep;
            std::string err;
            CHECK(op::preprocess_rgb24_to_patches(img, 756u, prep, err, true), err.c_str());
            float min_r = white_r_norm;
            const uint32_t mid_x = prep.plan.dst_width / 2u;
            for (uint32_t y = 0; y < prep.plan.dst_height; ++y) {
                min_r = std::min(min_r, prep.normalized_chw_f32[static_cast<size_t>(y) * prep.plan.dst_width + mid_x]);
            }
            const double min_luma = static_cast<double>(min_r) * op::kPixtralImageStd[0] + op::kPixtralImageMean[0];
            if (1.0 - min_luma < 0.08) all_h_phases_visible = false;
        }
        CHECK(all_h_phases_visible,
              "1-px horizontal minus-sign hairline MUST NEVER vanish at any row phase on 4K -> 756 downscale");
    }

    std::printf("[SUITE 8] Antialiased PIL.Image.BICUBIC (a=-0.5, scaled support) 1-px UI font preservation PASS\n");
}

// ============================================================================
// Suite 9 (OP-P2-1 + OP-P1-2): Malformed Input Hardening (INT32_MIN BMP,
//   Duplicate IHDR PNG) + PNG tRNS(0/2) + Progressive SOF2 / 4:1:1 / APP14 JPEG
// ============================================================================
namespace test_codec_helpers {

void push_be16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x >> 8));
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
}
void push_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
}
void push_le16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>(x >> 8));
}

void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
    push_be32(out, static_cast<uint32_t>(payload.size()));
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    push_be32(out, 0u);  // CRC ignored by decoder
}

std::vector<uint8_t> make_stored_zlib(const std::vector<uint8_t>& raw) {
    std::vector<uint8_t> z;
    z.push_back(0x78u);
    z.push_back(0x01u);
    z.push_back(0x01u);  // BFINAL=1, BTYPE=00 (stored)
    const uint16_t len = static_cast<uint16_t>(raw.size());
    push_le16(z, len);
    push_le16(z, static_cast<uint16_t>(~len));
    z.insert(z.end(), raw.begin(), raw.end());
    push_be32(z, 0u);    // Adler-32 placeholder
    return z;
}

std::vector<uint8_t> make_ihdr(uint32_t w, uint32_t h, uint8_t bit_depth, uint8_t color_type) {
    std::vector<uint8_t> p;
    push_be32(p, w);
    push_be32(p, h);
    p.push_back(bit_depth);
    p.push_back(color_type);
    p.push_back(0u);
    p.push_back(0u);
    p.push_back(0u);
    return p;
}

// Tiny MSB-first JPEG entropy bit writer with 0xFF 0x00 byte stuffing.
struct JpegBitWriter {
    std::vector<uint8_t> bytes;
    uint32_t acc = 0;
    int cnt = 0;

    void put_bits(uint32_t val, int nbits) {
        for (int i = nbits - 1; i >= 0; --i) {
            acc = (acc << 1) | ((val >> i) & 1u);
            ++cnt;
            if (cnt == 8) {
                const uint8_t b = static_cast<uint8_t>(acc & 0xFFu);
                bytes.push_back(b);
                if (b == 0xFFu) bytes.push_back(0x00u);
                acc = 0;
                cnt = 0;
            }
        }
    }
    void flush_ones() {
        if (cnt > 0) {
            put_bits((1u << (8 - cnt)) - 1u, 8 - cnt);
        }
    }
};

void append_jpeg_seg(std::vector<uint8_t>& out, uint8_t marker, const std::vector<uint8_t>& payload) {
    out.push_back(0xFFu);
    out.push_back(marker);
    push_be16(out, static_cast<uint16_t>(payload.size() + 2u));
    out.insert(out.end(), payload.begin(), payload.end());
}

// Build canonical DHT with 1 code at each bit length 1..N:
//   sym[0] -> 0 (1b), sym[1] -> 10 (2b), sym[2] -> 110 (3b), ...
void append_unary_dht(std::vector<uint8_t>& out, uint8_t tc_th, const std::vector<uint8_t>& syms) {
    std::vector<uint8_t> p;
    p.push_back(tc_th);
    for (size_t i = 0; i < 16u; ++i) p.push_back(i < syms.size() ? 1u : 0u);
    p.insert(p.end(), syms.begin(), syms.end());
    append_jpeg_seg(out, 0xC4u, p);
}

void write_unary_sym(JpegBitWriter& bw, int idx) {
    for (int i = 0; i < idx; ++i) bw.put_bits(1u, 1);
    bw.put_bits(0u, 1);
}

int bit_category(int v) {
    int a = std::abs(v);
    int c = 0;
    while (a > 0) { a >>= 1; ++c; }
    return c;
}

uint32_t encode_signed_bits(int v, int cat) {
    if (cat == 0) return 0u;
    if (v >= 0) return static_cast<uint32_t>(v);
    return static_cast<uint32_t>(v + ((1 << cat) - 1));
}

}  // namespace test_codec_helpers

void test_malformed_and_extended_decoders() {
    using namespace test_codec_helpers;

    // 1. OP-P2-1a: Crafted 54-byte BMP with height = INT32_MIN (0x80000000) -> ZERO UBSan & clean reject!
    {
        std::vector<uint8_t> bmp(54u, 0u);
        bmp[0] = 'B';
        bmp[1] = 'M';
        bmp[10] = 54u;           // pixel offset
        bmp[14] = 40u;           // BITMAPINFOHEADER
        bmp[18] = 4u;            // width = 4
        bmp[22] = 0x00u;         // height = 0x80000000 (INT32_MIN)
        bmp[23] = 0x00u;
        bmp[24] = 0x00u;
        bmp[25] = 0x80u;
        bmp[26] = 1u;            // planes
        bmp[28] = 24u;           // bpp = 24

        op::ImageHeaderInfo info;
        CHECK(!op::sniff_image_header(bmp.data(), bmp.size(), info),
              "BMP with height=INT32_MIN must be cleanly rejected by sniff_image_header (no UB)");
        op::RgbImage img;
        std::string err;
        CHECK(!op::decode_image_bytes_to_rgb24(bmp.data(), bmp.size(), img, err),
              "BMP with height=INT32_MIN must be cleanly rejected by decode_bmp_rgb24 (no UB)");
    }

    // 2. OP-P2-1b: Crafted PNG with duplicate IHDR (both consecutive and post-IDAT) -> reject!
    {
        const std::vector<uint8_t> raw_px = {0u, 10u, 20u, 30u};  // 1x1 RGB
        const auto zdata = make_stored_zlib(raw_px);
        const auto ihdr = make_ihdr(1u, 1u, 8u, 2u);

        // Consecutive duplicate IHDR
        std::vector<uint8_t> png_dup1 = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        append_png_chunk(png_dup1, "IHDR", ihdr);
        append_png_chunk(png_dup1, "IHDR", ihdr);
        append_png_chunk(png_dup1, "IDAT", zdata);
        append_png_chunk(png_dup1, "IEND", {});
        op::RgbImage img;
        std::string err;
        CHECK(!op::decode_image_bytes_to_rgb24(png_dup1.data(), png_dup1.size(), img, err),
              "PNG with consecutive duplicate IHDR must be rejected");

        // Post-IDAT duplicate IHDR
        std::vector<uint8_t> png_dup2 = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        append_png_chunk(png_dup2, "IHDR", ihdr);
        append_png_chunk(png_dup2, "IDAT", zdata);
        append_png_chunk(png_dup2, "IHDR", make_ihdr(2u, 2u, 8u, 2u));
        append_png_chunk(png_dup2, "IEND", {});
        CHECK(!op::decode_image_bytes_to_rgb24(png_dup2.data(), png_dup2.size(), img, err),
              "PNG with post-IDAT duplicate IHDR must be rejected");

        // IDAT before IHDR
        std::vector<uint8_t> png_no_ihdr_first = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        append_png_chunk(png_no_ihdr_first, "IDAT", zdata);
        append_png_chunk(png_no_ihdr_first, "IHDR", ihdr);
        append_png_chunk(png_no_ihdr_first, "IEND", {});
        CHECK(!op::decode_image_bytes_to_rgb24(png_no_ihdr_first.data(), png_no_ihdr_first.size(), img, err),
              "PNG with IDAT before IHDR must be rejected");
    }

    // 3. OP-P1-2: PNG tRNS key-color transparency on color_type 0 (Gray) and color_type 2 (RGB).
    {
        // Gray 2x1: px0=42 (matches tRNS key=42 -> transparent -> white 255), px1=100 (opaque -> 100)
        std::vector<uint8_t> png_g = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        append_png_chunk(png_g, "IHDR", make_ihdr(2u, 1u, 8u, 0u));
        append_png_chunk(png_g, "tRNS", {0x00u, 42u});
        append_png_chunk(png_g, "IDAT", make_stored_zlib({0u, 42u, 100u}));
        append_png_chunk(png_g, "IEND", {});
        op::RgbImage img;
        std::string err;
        CHECK(op::decode_image_bytes_to_rgb24(png_g.data(), png_g.size(), img, err),
              ("Gray tRNS PNG decode failed: " + err).c_str());
        CHECK(img.width == 2u && img.height == 1u &&
              img.rgb[0] == 255u && img.rgb[1] == 255u && img.rgb[2] == 255u &&
              img.rgb[3] == 100u && img.rgb[4] == 100u && img.rgb[5] == 100u,
              "PNG color_type=0 tRNS key-color must composite transparent pixel onto white");

        // RGB 2x1: px0=(10,20,30) (matches tRNS key -> white), px1=(50,100,150) (opaque)
        std::vector<uint8_t> png_rgb = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        append_png_chunk(png_rgb, "IHDR", make_ihdr(2u, 1u, 8u, 2u));
        append_png_chunk(png_rgb, "tRNS", {0u, 10u, 0u, 20u, 0u, 30u});
        append_png_chunk(png_rgb, "IDAT", make_stored_zlib({0u, 10u, 20u, 30u, 50u, 100u, 150u}));
        append_png_chunk(png_rgb, "IEND", {});
        CHECK(op::decode_image_bytes_to_rgb24(png_rgb.data(), png_rgb.size(), img, err),
              ("RGB tRNS PNG decode failed: " + err).c_str());
        CHECK(img.width == 2u && img.height == 1u &&
              img.rgb[0] == 255u && img.rgb[1] == 255u && img.rgb[2] == 255u &&
              img.rgb[3] == 50u && img.rgb[4] == 100u && img.rgb[5] == 150u,
              "PNG color_type=2 tRNS key-color must composite transparent pixel onto white");
    }

    // 4. OP-P1-2: Progressive JPEG (SOF2 = 0xC2) multi-scan (DC first + DC refine + AC first + AC refine)!
    {
        // Construct an 8x8 grayscale progressive JPEG whose accumulated unquantized coeffs are:
        //   zz[0] = (40 << 1) | 1 = 81   (qt=4 -> deq[0] = 324)
        //   zz[1] = (2 << 1) + 1  = 5    (qt=4 -> deq[1] = 20, natural pos 1)
        //   zz[2] = -1                   (qt=4 -> deq[8] = -4, natural pos 8)
        std::vector<uint8_t> jpg = {0xFFu, 0xD8u};
        {
            std::vector<uint8_t> dqt(65u, 4u);
            dqt[0] = 0x00u;  // 8-bit, id=0
            append_jpeg_seg(jpg, 0xDBu, dqt);
        }
        {
            // SOF2: 8-bit, 8x8, 1 component (id=1, 1x1, qt=0)
            append_jpeg_seg(jpg, 0xC2u, {8u, 0u, 8u, 0u, 8u, 1u, 1u, 0x11u, 0u});
        }
        // DC DHT id=0: syms 0..7
        append_unary_dht(jpg, 0x00u, {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u});
        // AC DHT id=0: 0x00 (EOB0), 0x01 (run=0,sz=1), 0x02 (run=0,sz=2)
        append_unary_dht(jpg, 0x10u, {0x00u, 0x01u, 0x02u});

        // Scan 1: DC first (Ss=0, Se=0, Ah=0, Al=1), dc_diff = +40 (cat=6)
        append_jpeg_seg(jpg, 0xDAu, {1u, 1u, 0x00u, 0u, 0u, 0x01u});
        {
            JpegBitWriter bw;
            const int cat = bit_category(40);  // 6
            write_unary_sym(bw, cat);
            bw.put_bits(encode_signed_bits(40, cat), cat);
            bw.flush_ones();
            jpg.insert(jpg.end(), bw.bytes.begin(), bw.bytes.end());
        }
        // Scan 2: DC refine (Ss=0, Se=0, Ah=1, Al=0), bit = 1 -> zz[0] = 81
        append_jpeg_seg(jpg, 0xDAu, {1u, 1u, 0x00u, 0u, 0u, 0x10u});
        {
            JpegBitWriter bw;
            bw.put_bits(1u, 1);
            bw.flush_ones();
            jpg.insert(jpg.end(), bw.bytes.begin(), bw.bytes.end());
        }
        // Scan 3: AC first (Ss=1, Se=63, Ah=0, Al=1): zz[1] = +2 << 1 = +4, then EOB0
        append_jpeg_seg(jpg, 0xDAu, {1u, 1u, 0x00u, 1u, 63u, 0x01u});
        {
            JpegBitWriter bw;
            write_unary_sym(bw, 2);  // sym 0x02: run=0, sz=2
            bw.put_bits(encode_signed_bits(2, 2), 2);
            write_unary_sym(bw, 0);  // sym 0x00: EOB0
            bw.flush_ones();
            jpg.insert(jpg.end(), bw.bytes.begin(), bw.bytes.end());
        }
        // Scan 4: AC refine (Ss=1, Se=63, Ah=1, Al=0):
        //   sym 0x01 (run=0, sz=1), sign=0 (-1); skips non-zero zz[1] refining with bit=1 (+4->+5),
        //   places -1 at first zero zz[2]; then EOB0.
        append_jpeg_seg(jpg, 0xDAu, {1u, 1u, 0x00u, 1u, 63u, 0x10u});
        {
            JpegBitWriter bw;
            write_unary_sym(bw, 1);  // sym 0x01: run=0, sz=1
            bw.put_bits(0u, 1);      // sign=0 -> -1
            bw.put_bits(1u, 1);      // refine non-zero zz[1]: +4 -> +5
            write_unary_sym(bw, 0);  // sym 0x00: EOB0
            bw.flush_ones();
            jpg.insert(jpg.end(), bw.bytes.begin(), bw.bytes.end());
        }
        jpg.push_back(0xFFu);
        jpg.push_back(0xD9u);

        op::RgbImage img;
        std::string err;
        CHECK(op::decode_image_bytes_to_rgb24(jpg.data(), jpg.size(), img, err),
              ("Progressive SOF2 JPEG decode failed: " + err).c_str());

        int32_t expected_deq[64] = {};
        expected_deq[0] = 81 * 4;
        expected_deq[1] = 5 * 4;
        expected_deq[8] = -1 * 4;
        uint8_t expected_pix[64] = {};
        op::img_detail::jpeg_idct_8x8(expected_deq, expected_pix);
        bool exact_prog = (img.width == 8u && img.height == 8u);
        if (exact_prog) {
            for (int i = 0; i < 64; ++i) {
                if (img.rgb[static_cast<size_t>(i) * 3u] != expected_pix[i]) {
                    exact_prog = false;
                    break;
                }
            }
        }
        CHECK(exact_prog, "Progressive SOF2 multi-scan JPEG must match exact reference IDCT pixel-for-pixel");
    }

    // 5. OP-P1-2: JPEG 4:1:1 (hs=4, vs=1) sampling factor + APP14/RGB raw RGB JPEG!
    {
        // 4:1:1 baseline 32x8 JPEG (Y: 4x1, Cb: 1x1, Cr: 1x1) with distinct brightness across 4 blocks
        std::vector<uint8_t> jpg411 = {0xFFu, 0xD8u};
        {
            std::vector<uint8_t> dqt(65u, 8u);
            dqt[0] = 0x00u;
            append_jpeg_seg(jpg411, 0xDBu, dqt);
        }
        // SOF0: 32x8, 3 comps: id=1 (4x1), id=2 (1x1), id=3 (1x1)
        append_jpeg_seg(jpg411, 0xC0u, {8u, 0u, 8u, 0u, 32u, 3u,
                                        1u, 0x41u, 0u,
                                        2u, 0x11u, 0u,
                                        3u, 0x11u, 0u});
        append_unary_dht(jpg411, 0x00u, {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u});
        append_unary_dht(jpg411, 0x10u, {0x00u});
        append_jpeg_seg(jpg411, 0xDAu, {3u, 1u, 0x00u, 2u, 0x00u, 3u, 0x00u, 0u, 63u, 0u});
        {
            JpegBitWriter bw;
            // 4 Y blocks: dc_pred deltas = -50, +100 (net +50), 0, 0 -> Y ≈ 78, 178, 178, 178
            const int y_deltas[4] = {-50, 100, 0, 0};
            for (int b = 0; b < 4; ++b) {
                const int cat = bit_category(y_deltas[b]);
                write_unary_sym(bw, cat);
                if (cat > 0) bw.put_bits(encode_signed_bits(y_deltas[b], cat), cat);
                write_unary_sym(bw, 0);  // EOB
            }
            // Cb=0, Cr=0 -> gray
            for (int c = 0; c < 2; ++c) {
                write_unary_sym(bw, 0);  // DC delta=0
                write_unary_sym(bw, 0);  // EOB
            }
            bw.flush_ones();
            jpg411.insert(jpg411.end(), bw.bytes.begin(), bw.bytes.end());
        }
        jpg411.push_back(0xFFu);
        jpg411.push_back(0xD9u);

        op::RgbImage img411;
        std::string err;
        CHECK(op::decode_image_bytes_to_rgb24(jpg411.data(), jpg411.size(), img411, err),
              ("4:1:1 JPEG decode failed: " + err).c_str());
        CHECK(img411.width == 32u && img411.height == 8u &&
              std::abs(static_cast<int>(img411.rgb[0]) - 78) <= 1 &&
              std::abs(static_cast<int>(img411.rgb[8 * 3]) - 178) <= 1,
              "4:1:1 JPEG (hs=4, vs=1) must decode all 4 luma blocks cleanly");

        // APP14 Adobe transform=0 raw RGB JPEG (8x8): R=200 (dc=+72), G=50 (dc=-78), B=128 (dc=0)
        std::vector<uint8_t> jpgrgb = {0xFFu, 0xD8u};
        append_jpeg_seg(jpgrgb, 0xEEu, {'A','d','o','b','e', 0u, 100u, 0u, 0u, 0u, 0u, 0u});  // transform=0 (RGB)
        {
            std::vector<uint8_t> dqt(65u, 8u);
            dqt[0] = 0x00u;
            append_jpeg_seg(jpgrgb, 0xDBu, dqt);
        }
        append_jpeg_seg(jpgrgb, 0xC0u, {8u, 0u, 8u, 0u, 8u, 3u,
                                        'R', 0x11u, 0u,
                                        'G', 0x11u, 0u,
                                        'B', 0x11u, 0u});
        append_unary_dht(jpgrgb, 0x00u, {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u});
        append_unary_dht(jpgrgb, 0x10u, {0x00u});
        append_jpeg_seg(jpgrgb, 0xDAu, {3u, 'R', 0x00u, 'G', 0x00u, 'B', 0x00u, 0u, 63u, 0u});
        {
            JpegBitWriter bw;
            const int dcs[3] = {72, -78, 0};
            for (int c = 0; c < 3; ++c) {
                const int cat = bit_category(dcs[c]);
                write_unary_sym(bw, cat);
                if (cat > 0) bw.put_bits(encode_signed_bits(dcs[c], cat), cat);
                write_unary_sym(bw, 0);  // EOB
            }
            bw.flush_ones();
            jpgrgb.insert(jpgrgb.end(), bw.bytes.begin(), bw.bytes.end());
        }
        jpgrgb.push_back(0xFFu);
        jpgrgb.push_back(0xD9u);

        op::RgbImage imgrgb;
        CHECK(op::decode_image_bytes_to_rgb24(jpgrgb.data(), jpgrgb.size(), imgrgb, err),
              ("APP14 RGB JPEG decode failed: " + err).c_str());
        CHECK(imgrgb.width == 8u && imgrgb.height == 8u &&
              std::abs(static_cast<int>(imgrgb.rgb[0]) - 200) <= 1 &&
              std::abs(static_cast<int>(imgrgb.rgb[1]) - 50) <= 1 &&
              std::abs(static_cast<int>(imgrgb.rgb[2]) - 128) <= 1,
              "APP14/RGB JPEG must bypass YCbCr conversion and preserve exact RGB channels");
    }

    std::printf("[SUITE 9] Malformed INT32_MIN BMP / dup-IHDR PNG + tRNS(0/2) + Progressive SOF2 / 4:1:1 / APP14 RGB JPEG PASS\n");
}

// ============================================================================
// Suite 10 (OP-P0-1 + OP-P1-3 + OP-P0-4): Pinned Bounce Cache RAII &
//   Screenshot-A vs Screenshot-B Prefix-Cache Digest Separation!
// ============================================================================
namespace bounce_test_state {
int g_free_count = 0;
void mock_host_free(void* p) noexcept {
    if (p) {
        ++g_free_count;
        std::free(p);
    }
}
}  // namespace bounce_test_state

void test_pinned_bounce_cache_and_screenshot_isolation() {
    // 1. Verify OP-P0-1 default policy & OpticPakPinnedBounceCache reuse / RAII teardown.
#if defined(__linux__) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP))
    {
        op::OpticPakRuntimeConfig hip_cfg;
        CHECK(!hip_cfg.allow_pin_host_mmap,
              "allow_pin_host_mmap MUST default to false on AMD HIP/ROCm Linux (OP-P0-1)");
    }
#endif
    bounce_test_state::g_free_count = 0;
    {
        op::OpticPakPinnedBounceCache cache;
        CHECK(cache.total_allocated_bytes() == 0u, "fresh bounce cache starts at 0 bytes");
        CHECK(!cache.has_capacity(2u, 1024u), "empty cache reports no capacity");

        cache.slots[0] = std::malloc(4096u);
        cache.slot_bytes[0] = 4096u;
        cache.slots[1] = std::malloc(4096u);
        cache.slot_bytes[1] = 4096u;
        cache.free_fn = &bounce_test_state::mock_host_free;
        cache.mmap_pin_failed = true;

        CHECK(cache.has_capacity(2u, 4096u), "cache reports capacity for 2 x 4096");
        CHECK(!cache.has_capacity(2u, 8192u), "cache rejects undersized capacity");
        CHECK(cache.total_allocated_bytes() == 8192u, "total_allocated_bytes == 8192");

        // Move constructor transfers ownership cleanly with 0 premature frees.
        op::OpticPakPinnedBounceCache moved(std::move(cache));
        CHECK(bounce_test_state::g_free_count == 0, "move ctor must not free transferred slots");
        CHECK(cache.total_allocated_bytes() == 0u && !cache.mmap_pin_failed, "moved-from cache must be empty");
        CHECK(moved.has_capacity(2u, 4096u) && moved.mmap_pin_failed, "moved-to cache retains slots & latch");

        // Explicit release frees both slots and resets mmap_pin_failed.
        moved.release();
        CHECK(bounce_test_state::g_free_count == 2, "release() must free both slots exactly once");
        CHECK(moved.total_allocated_bytes() == 0u && !moved.mmap_pin_failed, "post-release cache is clean");
    }
    CHECK(bounce_test_state::g_free_count == 2, "destructor after release() must not double-free");

    // 2. OP-P0-4: Screenshot A vs Screenshot B have 100% identical [IMG]=10 token IDs
    //    but MUST produce distinct content_hash & omni_block_digests (preventing KV collision!).
    op::RgbImage ss_a, ss_b;
    ss_a.width = 756u; ss_a.height = 756u;
    ss_a.rgb.assign(static_cast<size_t>(756u) * 756u * 3u, 240u);
    ss_b = ss_a;
    // Flip a small 14x14 UI badge on Screenshot B
    for (uint32_t y = 100u; y < 114u; ++y) {
        for (uint32_t x = 100u; x < 114u; ++x) {
            ss_b.rgb[(static_cast<size_t>(y) * 756u + x) * 3u] = 10u;
        }
    }
    op::PreprocessedPatches prep_a, prep_b;
    std::string err;
    CHECK(op::preprocess_rgb24_to_patches(ss_a, 756u, prep_a, err), err.c_str());
    CHECK(op::preprocess_rgb24_to_patches(ss_b, 756u, prep_b, err), err.c_str());
    CHECK(prep_a.placeholder_tokens == prep_b.placeholder_tokens,
          "Screenshot A and Screenshot B emit 100% identical [IMG]=10 token IDs");
    CHECK(prep_a.content_hash != prep_b.content_hash,
          "Screenshot A and Screenshot B MUST have distinct SHA-256 content_hash");

    auto build_tbl = [&](const op::PreprocessedPatches& p, const op::Fingerprint128& proj_h) {
        omni::EmbedOverrideTable tbl;
        tbl.hidden_dim = omni::kOmniHiddenDim;
        tbl.n_overrides = static_cast<int32_t>(p.plan.num_img_tokens());
        tbl.owned_embeds_fp16.assign(static_cast<size_t>(tbl.n_overrides) * omni::kOmniHiddenDim, 0x3C00u);
        for (size_t i = 0; i < p.placeholder_tokens.size(); ++i) {
            if (p.placeholder_tokens[i] == op::kTokImg) {
                tbl.override_seq_pos.push_back(2 + static_cast<int32_t>(i));
                tbl.override_phase.push_back(omni::kOmniPhaseVision);
            }
        }
        omni::MultimodalSpan sp{};
        sp.modality = omni::OmniModality::VisionImage;
        sp.seq_start = 2;
        sp.seq_len = static_cast<int32_t>(p.placeholder_tokens.size());
        sp.embed_offset = 0;
        sp.embed_count = tbl.n_overrides;
        sp.meta_index = 0;
        sp.lora_phase_id = omni::kOmniPhaseVision;
        tbl.spans.push_back(sp);

        omni::VisionSpanMeta vm{};
        vm.seq_start = 2;
        vm.seq_len = sp.seq_len;
        vm.embed_count = sp.embed_count;
        vm.grid_t = 1;
        vm.grid_h = static_cast<int32_t>(p.plan.merged_h);
        vm.grid_w = static_cast<int32_t>(p.plan.merged_w);
        vm.encoder_id = omni::kOmniEncoderPixtralFp16;
        vm.content_hash = hf::Hash128{p.content_hash.hi, p.content_hash.lo};
        vm.projector_hash = hf::Hash128{proj_h.hi, proj_h.lo};
        tbl.vision_spans.push_back(vm);
        return tbl;
    };

    const op::Fingerprint128 proj_v1{0x1111222233334444ULL, 0x5555666677778888ULL};
    const op::Fingerprint128 proj_v2{0xAAAABBBBCCCCDDDDULL, 0xEEEEFFFF00001111ULL};
    const auto tbl_a = build_tbl(prep_a, proj_v1);
    const auto tbl_b = build_tbl(prep_b, proj_v1);
    const auto tbl_a_p2 = build_tbl(prep_a, proj_v2);

    const int n_toks = 2 + static_cast<int>(prep_a.placeholder_tokens.size()) + 1;
    const auto dig_a = omni::omni_block_digests(tbl_a, n_toks);
    const auto dig_b = omni::omni_block_digests(tbl_b, n_toks);
    const auto dig_a_p2 = omni::omni_block_digests(tbl_a_p2, n_toks);

    CHECK(dig_a != dig_b, "Screenshot A vs Screenshot B MUST produce distinct prefix block digests");
    CHECK(dig_a != dig_a_p2, "Changing projector_hash MUST produce distinct prefix block digests");

    std::printf("[SUITE 10] OpticPakPinnedBounceCache RAII & Screenshot-A vs Screenshot-B digest isolation PASS\n");
}

}  // namespace

int main() {
    test_real_weight_store();
    test_c2b_anchored_reentry_parity();
    test_real_twin_heads();
    test_staging_budget_and_aliasing();
    test_image_decoders_on_real_fixtures();
    test_preprocess_and_tokens();
    test_training_exact_pixtral_and_omni_contract();
    test_pil_bicubic_antialiased_ui_fonts();
    test_malformed_and_extended_decoders();
    test_pinned_bounce_cache_and_screenshot_isolation();

    std::printf("RESULT (test_w79_opticpak_cpu): %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
