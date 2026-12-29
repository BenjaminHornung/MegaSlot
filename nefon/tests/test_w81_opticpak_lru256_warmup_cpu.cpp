// ============================================================================
// Wave-81/82 Pure-CPU Verification Suite:
//   - 256-entry LRU cache (NEFON_OPTICPAK_LRU_CAP, default 256), eviction order,
//     cap=0 disable, dynamic shrink, selective evict_cached_image_bytes
//   - Zero collision on swapped-color identical-dimension images + preprocess
//     max_side key separation + hash-before-decode
//   - Clean 2x2 flag decoupling (async_pipeline vs wmma_attn) and independent
//     overflow-safe d_nonfinite_flag tail-borrow guard
//   - Synthetic 24-bit BMP warmup generator + size parser + decode/plan parity
//   - OpticPakBootWarmupRunner RAII cancel / concurrent stop / start-after-stop
//   - settings_registry.hpp defaults for all new/decoupled OpticPak settings
// ============================================================================

#include "nemochonk_opticpak_runtime.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace op = hf::nemochonk::opticpak;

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

op::OpticPakEncodedImage make_dummy_encoded(uint16_t tag, uint32_t m_tokens = 4u) {
    op::OpticPakEncodedImage img;
    img.embeds_fp16.assign(static_cast<size_t>(m_tokens) * 8u, tag);
    img.placeholder_tokens.assign(m_tokens, op::kTokImg);
    img.content_hash = {tag, static_cast<uint64_t>(tag) ^ 0xA5A5A5A5ULL};
    img.projector_hash = {0x12345678ULL, 0x9ABCDEF0ULL};
    img.stats.num_img_tokens = m_tokens;
    img.stats.permanent_vram_bytes = 0ULL;
    return img;
}

std::vector<uint8_t> make_two_half_bmp(uint32_t w, uint32_t h,
                                       uint8_t r0, uint8_t g0, uint8_t b0,
                                       uint8_t r1, uint8_t g1, uint8_t b1) {
    const size_t row_stride = ((static_cast<size_t>(w) * 3u) + 3u) & ~size_t(3u);
    const size_t pixel_bytes = row_stride * static_cast<size_t>(h);
    std::vector<uint8_t> bmp(54u + pixel_bytes, 0u);
    auto wr16 = [&](size_t off, uint16_t v) {
        bmp[off] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto wr32 = [&](size_t off, uint32_t v) {
        bmp[off] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        bmp[off + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        bmp[off + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    bmp[0] = 'B';
    bmp[1] = 'M';
    wr32(2u, static_cast<uint32_t>(bmp.size()));
    wr32(10u, 54u);
    wr32(14u, 40u);
    wr32(18u, w);
    wr32(22u, h);
    wr16(26u, 1u);
    wr16(28u, 24u);
    wr32(34u, static_cast<uint32_t>(pixel_bytes));
    for (uint32_t y = 0u; y < h; ++y) {
        const bool top_half = (y < h / 2u);
        const uint32_t src_y = h - 1u - y;
        uint8_t* row = bmp.data() + 54u + static_cast<size_t>(src_y) * row_stride;
        for (uint32_t x = 0u; x < w; ++x) {
            row[x * 3u + 0u] = top_half ? b0 : b1;
            row[x * 3u + 1u] = top_half ? g0 : g1;
            row[x * 3u + 2u] = top_half ? r0 : r1;
        }
    }
    return bmp;
}

void test_lru_256_eviction_and_controls() {
    op::OpticPakRuntime rt;
    CHECK(op::OpticPakRuntime::kEncodedImageLruCapacity == 256u,
          "default kEncodedImageLruCapacity must be 256");
    CHECK(rt.encoded_image_cache_capacity() == 256u,
          "runtime default LRU capacity must be 256");

    std::vector<std::vector<uint8_t>> payloads;
    payloads.reserve(270u);
    for (uint32_t i = 0u; i < 270u; ++i) {
        std::vector<uint8_t> b(32u, 0u);
        std::memcpy(b.data(), &i, sizeof(i));
        b[15] = static_cast<uint8_t>(i & 0xFFu);
        b[31] = static_cast<uint8_t>((i >> 8) & 0xFFu);
        payloads.push_back(std::move(b));
    }

    // Insert 256 unique entries: ALL 256 must remain resident (zero eviction storm!).
    for (uint32_t i = 0u; i < 256u; ++i) {
        rt.insert_cached_image_bytes(
            payloads[i].data(), payloads[i].size(), make_dummy_encoded(static_cast<uint16_t>(i + 1u)));
    }
    CHECK(rt.encoded_image_cache_size() == 256u, "all 256 entries must fit without eviction");

    // Touch entry 0 so it becomes MRU; then entry 1 is LRU and must evict first when inserting 256.
    op::OpticPakEncodedImage out;
    CHECK(rt.lookup_cached_image_bytes(payloads[0].data(), payloads[0].size(), out),
          "entry 0 must hit before overflow");
    CHECK(out.stats.used_encode_cache && out.stats.permanent_vram_bytes == 0ULL &&
              !out.embeds_fp16.empty() && out.embeds_fp16[0] == 1u,
          "entry 0 hit must return exact payload and 0 B VRAM");

    rt.insert_cached_image_bytes(
        payloads[256].data(), payloads[256].size(), make_dummy_encoded(257u));
    CHECK(rt.encoded_image_cache_size() == 256u, "LRU size must stay capped at 256 after 257th insert");
    CHECK(rt.lookup_cached_image_bytes(payloads[0].data(), payloads[0].size(), out),
          "recently touched entry 0 must survive 257th insert");
    CHECK(!rt.lookup_cached_image_bytes(payloads[1].data(), payloads[1].size(), out),
          "least-recently-used entry 1 must be evicted on 257th insert");
    CHECK(rt.lookup_cached_image_bytes(payloads[256].data(), payloads[256].size(), out) &&
              out.embeds_fp16[0] == 257u,
          "newly inserted entry 256 must hit");

    // Selective eviction must remove only the targeted entry (preserving real user entries).
    CHECK(rt.evict_cached_image_bytes(payloads[256].data(), payloads[256].size()),
          "evict_cached_image_bytes must return true for present key");
    CHECK(!rt.evict_cached_image_bytes(payloads[256].data(), payloads[256].size()),
          "evict_cached_image_bytes must return false on second call");
    CHECK(rt.encoded_image_cache_size() == 255u, "selective evict must remove exactly 1 entry");
    CHECK(rt.lookup_cached_image_bytes(payloads[0].data(), payloads[0].size(), out),
          "selective evict must leave unrelated entry 0 intact");

    // Dynamic shrink and cap=0 disable behavior.
    rt.set_encoded_image_cache_capacity(16u);
    CHECK(rt.encoded_image_cache_size() == 16u, "shrinking cap to 16 must trim immediately");
    rt.set_encoded_image_cache_capacity(0u);
    CHECK(rt.encoded_image_cache_size() == 0u, "setting cap to 0 must clear LRU");
    rt.insert_cached_image_bytes(payloads[260].data(), payloads[260].size(), make_dummy_encoded(500u));
    CHECK(rt.encoded_image_cache_size() == 0u, "cap=0 must refuse inserts");
    CHECK(!rt.lookup_cached_image_bytes(payloads[260].data(), payloads[260].size(), out),
          "cap=0 must always miss");

    std::printf("[TEST 1] 256-entry LRU eviction, MRU touch, selective evict & cap=0 PASS\n");
}

void test_swapped_colors_zero_collision() {
    const auto bmp_rb = make_two_half_bmp(64u, 64u, 220u, 20u, 30u, 20u, 60u, 230u);
    const auto bmp_br = make_two_half_bmp(64u, 64u, 20u, 60u, 230u, 220u, 20u, 30u);
    CHECK(bmp_rb.size() == bmp_br.size(), "swapped-color BMPs must have identical byte size");
    CHECK(bmp_rb != bmp_br, "swapped-color BMP bytes must differ");

    op::RgbImage img_rb, img_br;
    std::string err;
    CHECK(op::decode_image_bytes_to_rgb24(bmp_rb.data(), bmp_rb.size(), img_rb, err), err.c_str());
    CHECK(op::decode_image_bytes_to_rgb24(bmp_br.data(), bmp_br.size(), img_br, err), err.c_str());
    CHECK(img_rb.width == 64u && img_rb.height == 64u && img_br.width == 64u && img_br.height == 64u,
          "decoded swapped-color dims must match");

    op::PreprocessedPatches prep_rb, prep_br;
    CHECK(op::preprocess_rgb24_to_patches(img_rb, 756u, prep_rb, err), err.c_str());
    CHECK(op::preprocess_rgb24_to_patches(img_br, 756u, prep_br, err), err.c_str());
    CHECK(prep_rb.placeholder_tokens == prep_br.placeholder_tokens,
          "same-size swapped-color images share identical placeholder tokens");
    CHECK(prep_rb.content_hash != prep_br.content_hash,
          "swapped-color images MUST produce distinct content_hash");

    // LRU lookup must never collide between swapped colors OR across different max_side values.
    op::OpticPakRuntime rt;
    rt.insert_cached_image_bytes(bmp_rb.data(), bmp_rb.size(), make_dummy_encoded(0x1111u), 756u);
    op::OpticPakEncodedImage out;
    CHECK(rt.lookup_cached_image_bytes(bmp_rb.data(), bmp_rb.size(), out, 756u) &&
              out.embeds_fp16[0] == 0x1111u,
          "exact key (rb, 756) must hit");
    CHECK(!rt.lookup_cached_image_bytes(bmp_br.data(), bmp_br.size(), out, 756u),
          "swapped-color image (br, 756) MUST miss (0 collision)");
    CHECK(!rt.lookup_cached_image_bytes(bmp_rb.data(), bmp_rb.size(), out, 336u),
          "different max_side (rb, 336) MUST miss (preprocess key separation)");

    rt.insert_cached_image_bytes(bmp_br.data(), bmp_br.size(), make_dummy_encoded(0x2222u), 756u);
    CHECK(rt.lookup_cached_image_bytes(bmp_rb.data(), bmp_rb.size(), out, 756u) &&
              out.embeds_fp16[0] == 0x1111u,
          "rb entry stays exact");
    CHECK(rt.lookup_cached_image_bytes(bmp_br.data(), bmp_br.size(), out, 756u) &&
              out.embeds_fp16[0] == 0x2222u,
          "br entry stays exact");

    std::printf("[TEST 2] Swapped-color zero-collision & preprocess-key separation PASS\n");
}

void test_2x2_flag_decoupling_and_nonfinite_guard() {
    constexpr uint64_t kActTotal = 37ULL * 1024ULL * 1024ULL + 17ULL;  // unaligned on purpose
    const uint64_t aligned_off = op::align_up_256(kActTotal);
    constexpr uint64_t kEnoughPool = 96ULL << 20;

    for (int a = 0; a <= 1; ++a) {
        for (int w = 0; w <= 1; ++w) {
            op::OpticPakRuntimeConfig cfg;
            cfg.async_pipeline = (a != 0);
            cfg.wmma_attn = (w != 0);
            CHECK(!cfg.boot_prefetch, "boot_prefetch must default false independently of async_pipeline");
            CHECK(cfg.lru_cap == 256u, "lru_cap must default 256");

            const auto f_ok = op::resolve_opticpak_exec_flags(cfg, true, kEnoughPool, kActTotal);
            CHECK(f_ok.use_async_ring_pipeline == (a != 0),
                  "async_pipeline must solely control use_async_ring_pipeline");
            CHECK(f_ok.use_wmma_attn == (w != 0),
                  "wmma_attn must solely control use_wmma_attn");
            CHECK(f_ok.use_fast_compute_kernels == (w != 0),
                  "vec4/beta=1 fast compute kernels must be controlled ONLY by wmma_attn");
            CHECK(f_ok.borrow_nonfinite_flag && f_ok.nonfinite_flag_offset == aligned_off,
                  "nonfinite flag tail borrow must work independently across all 2x2 combinations when headroom >= 256 B");

            // Tight borrowed pool (< align_up_256(total) + 256) MUST NOT borrow tail!
            const auto f_tight = op::resolve_opticpak_exec_flags(cfg, true, aligned_off + 255ULL, kActTotal);
            CHECK(!f_tight.borrow_nonfinite_flag && f_tight.nonfinite_flag_offset == 0ULL,
                  "tight borrowed pool (255 B tail) must fall back to owned dev_malloc flag");

            // Exact boundary (align_up_256(total) + 256) MUST succeed.
            const auto f_exact = op::resolve_opticpak_exec_flags(cfg, true, aligned_off + 256ULL, kActTotal);
            CHECK(f_exact.borrow_nonfinite_flag && f_exact.nonfinite_flag_offset == aligned_off,
                  "exact 256 B tail headroom must allow flag borrow");

            // Non-borrowed activation pool MUST fall back to owned dev_malloc flag.
            const auto f_noborrow = op::resolve_opticpak_exec_flags(cfg, false, kEnoughPool, kActTotal);
            CHECK(!f_noborrow.borrow_nonfinite_flag,
                  "non-borrowed activation pool must never borrow nonfinite flag");

            // Overflow near UINT64_MAX must fail closed without wrap-around.
            const auto f_ovf = op::resolve_opticpak_exec_flags(cfg, true, UINT64_MAX, UINT64_MAX - 10ULL);
            CHECK(!f_ovf.borrow_nonfinite_flag,
                  "near-UINT64_MAX layout size must fail closed to owned dev_malloc flag");
        }
    }

    std::printf("[TEST 3] Clean 2x2 flag decoupling & overflow-safe nonfinite-flag guard PASS\n");
}

void test_synthetic_bmp_and_warmup_sizes() {
    const auto sizes_def = op::parse_opticpak_warmup_sizes("");
    CHECK(sizes_def.size() == 1u && sizes_def[0].first == 1280u && sizes_def[0].second == 720u,
          "empty warmup size spec must default to 1280x720");

    const auto sizes_multi = op::parse_opticpak_warmup_sizes("640x360, 336X336, 0x0, bad, 1280x720");
    CHECK(sizes_multi.size() == 3u &&
              sizes_multi[0] == std::make_pair(640u, 360u) &&
              sizes_multi[1] == std::make_pair(336u, 336u) &&
              sizes_multi[2] == std::make_pair(1280u, 720u),
          "warmup size parser must accept valid WxH/WXH entries and skip invalid ones");

    const auto sizes_bad = op::parse_opticpak_warmup_sizes("16x16,99999x100,1280x720px");
    CHECK(sizes_bad.empty(), "all-invalid warmup size spec must produce empty list");

    // Verify synthetic BMP decodes cleanly via production decoder and matches expected ViT patch plans.
    struct Expect { uint32_t w, h, dst_w, dst_h, n_patches, n_toks; };
    const Expect cases[] = {
        {1280u, 720u, 756u, 420u, 1620u, 405u},
        {640u,  360u, 644u, 364u, 1196u, 299u},
        {336u,  336u, 336u, 336u, 576u,  144u},
    };
    for (const auto& c : cases) {
        const auto bmp = op::build_synthetic_bmp_rgb24(c.w, c.h);
        CHECK(!bmp.empty(), "build_synthetic_bmp_rgb24 must succeed");
        op::RgbImage img;
        std::string err;
        CHECK(op::decode_image_bytes_to_rgb24(bmp.data(), bmp.size(), img, err),
              ("synthetic BMP decode failed: " + err).c_str());
        CHECK(img.width == c.w && img.height == c.h, "decoded synthetic BMP dimensions must match");
        op::AspectResizePlan plan;
        CHECK(op::compute_aspect_preserving_plan(img.height, img.width, 756u, plan),
              "aspect plan must succeed");
        CHECK(plan.dst_width == c.dst_w && plan.dst_height == c.dst_h &&
                  plan.num_patches() == c.n_patches && plan.num_img_tokens() == c.n_toks,
              "synthetic BMP plan dimensions/tokens must match Playwright/OpticPak geometry");
    }

    CHECK(op::build_synthetic_bmp_rgb24(0u, 336u).empty(), "zero-width synthetic BMP must fail closed");
    std::printf("[TEST 4] Synthetic 24-bit BMP warmup generator & size parser PASS\n");
}

void test_warmup_runner_raii_cancel_and_join() {
    // 1. Cooperative cancel while active + idempotent stop() from two threads.
    {
        op::OpticPakBootWarmupRunner runner;
        std::atomic<bool> entered{false};
        std::atomic<bool> exited{false};
        CHECK(runner.start([&](const std::atomic<bool>& stop_flag) {
            entered.store(true, std::memory_order_release);
            while (!stop_flag.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            exited.store(true, std::memory_order_release);
        }), "warmup runner start must succeed");

        // Second start while running must be rejected cleanly.
        CHECK(!runner.start([](const std::atomic<bool>&) {}),
              "duplicate start while running must return false");

        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::thread t1([&]() { runner.stop(); });
        std::thread t2([&]() { runner.stop(); });
        t1.join();
        t2.join();
        CHECK(exited.load(std::memory_order_acquire), "runner must observe cancel and exit before stop() returns");
        CHECK(!runner.joinable(), "runner thread must be joined after stop()");
        CHECK(!runner.start([](const std::atomic<bool>&) {}), "start after stop must return false");
    }

    // 2. Destructor RAII cancel/join without explicit stop().
    std::atomic<bool> dtor_exited{false};
    {
        op::OpticPakBootWarmupRunner runner;
        std::atomic<bool> entered{false};
        CHECK(runner.start([&](const std::atomic<bool>& stop_flag) {
            entered.store(true, std::memory_order_release);
            while (!stop_flag.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            dtor_exited.store(true, std::memory_order_release);
        }), "warmup runner dtor test start must succeed");
        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }
    CHECK(dtor_exited.load(std::memory_order_acquire), "destructor must cancel and join background warmup thread");

    // 3. Exception thrown inside job must be caught cleanly (no std::terminate).
    {
        op::OpticPakBootWarmupRunner runner;
        CHECK(runner.start([](const std::atomic<bool>&) {
            throw std::runtime_error("synthetic warmup error");
        }), "exception test start must succeed");
        runner.stop();
        CHECK(!runner.joinable(), "exception-throwing job must still join cleanly");
    }

    std::printf("[TEST 5] OpticPakBootWarmupRunner RAII cancel, concurrent stop & exception safety PASS\n");
}

void test_settings_registry_entries() {
    namespace st = hf::settings;

    const st::Spec* lru = st::find_spec("NEFON_OPTICPAK_LRU_CAP");
    CHECK(lru && lru->type == st::Type::Int && std::strcmp(lru->default_value, "256") == 0,
          "NEFON_OPTICPAK_LRU_CAP must be registered as Int with default 256");

    const st::Spec* pref = st::find_spec("NEFON_OPTICPAK_PREFETCH");
    CHECK(pref && pref->type == st::Type::Bool && std::strcmp(pref->default_value, "0") == 0,
          "NEFON_OPTICPAK_PREFETCH must be registered as Bool with default 0");

    const st::Spec* warm = st::find_spec("NEFON_OPTICPAK_BOOT_WARMUP");
    CHECK(warm && warm->type == st::Type::Bool && std::strcmp(warm->default_value, "0") == 0,
          "NEFON_OPTICPAK_BOOT_WARMUP must be registered as Bool with default 0");

    const st::Spec* wsize = st::find_spec("NEFON_OPTICPAK_WARMUP_SIZES");
    CHECK(wsize && wsize->type == st::Type::String && std::strcmp(wsize->default_value, "1280x720") == 0,
          "NEFON_OPTICPAK_WARMUP_SIZES must be registered as String with default 1280x720");

    const st::Spec* ap = st::find_spec("NEFON_OPTICPAK_ASYNC_PIPELINE");
    CHECK(ap && ap->type == st::Type::Bool && std::strcmp(ap->default_value, "0") == 0,
          "NEFON_OPTICPAK_ASYNC_PIPELINE must stay default 0");

    const st::Spec* wa = st::find_spec("NEFON_OPTICPAK_WMMA_ATTN");
    CHECK(wa && wa->type == st::Type::Bool && std::strcmp(wa->default_value, "0") == 0,
          "NEFON_OPTICPAK_WMMA_ATTN must stay default 0");

    std::printf("[TEST 6] settings_registry.hpp OpticPak entries & defaults PASS\n");
}

}  // namespace

int main() {
    test_lru_256_eviction_and_controls();
    test_swapped_colors_zero_collision();
    test_2x2_flag_decoupling_and_nonfinite_guard();
    test_synthetic_bmp_and_warmup_sizes();
    test_warmup_runner_raii_cancel_and_join();
    test_settings_registry_entries();

    std::printf("RESULT (test_w81_opticpak_lru256_warmup_cpu): %d passed, %d failed\n",
                g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
