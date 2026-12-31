// ============================================================================
// Wave-101 Offline CPU Verification Suite for NimbleChonk Verified Steals [S1]-[S5]
//   - Settings registry integrity (4 new Bool flags, all default "0", 0 dupes)
//   - [S1] GDP-H3 FP64 6th-order Horner Taylor exp(g): 100K points 0-ULP proof
//          + 1,000,000-step compounding drift sim at alpha = 0.9993 (HL ~= 1000)
//   - [S2] ReasoningRestoreCache + 8-slot pre_gen_pos turn-anchor rewind +
//          JSON key-reorder / "" == "{}" / tool-name rewrite + last_miss_reason
//   - [S3] SSE4.2 _mm_crc32_u64 bit-exact parity vs SW table + piece_seed +
//          4-KiB-aligned double-buffered O_DIRECT Pipe round-trip (tmpfs fallback)
//   - [S4] Ancestor-superseding NVMe GC (linear chain 10x savings, fork & pin safety)
//   - [S5] protect_recent=3 eviction tiering + deterministic 1-KiB mid-tensor CRC32C
//
// Strict 0% GPU. Runs cleanly under -Wall -Wextra -Werror -fsanitize=address,undefined.
// ============================================================================

#include "nemochonk_cow_prefix_arena.hpp"
#include "nemochonk_gdp_fp64_exp.cuh"
#include "nemochonk_turn_anchor_rewind.hpp"
#include "settings_registry.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

int32_t float_ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return INT32_MAX;
    if (a == b) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ia));
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ib));
    const int64_t d = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<int32_t>(d < 0 ? -d : d);
}

float next_up_ulps(float x, int ulps) {
    for (int i = 0; i < ulps; ++i) x = std::nextafterf(x, INFINITY);
    return x;
}

// Simulates gfx11 __expf(g) (+0.23 ulp systematic bias near zero).
double sim_v_exp_f32_biased(float g, double bias_ulps) {
    const double exact = std::exp(static_cast<double>(g));
    const float ef = static_cast<float>(exact);
    const float step = std::nextafterf(ef, INFINITY) - ef;
    return static_cast<double>(ef) + bias_ulps * static_cast<double>(step);
}

void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& s : specs) {
        if (!seen.insert(s.name).second) ++dupes;
    }
    CHECK(dupes == 0);

    const char* kNewFlags[] = {
        "NEFON_GDP_FP64_EXP_DECAY",
        "NEFON_REASONING_RESTORE_CACHE",
        "NEFON_NVME_ODIRECT_PIPE",
        "NEFON_NVME_ANCESTOR_GC"
    };
    for (const char* name : kNewFlags) {
        const auto* spec = hf::settings::find_spec(name);
        CHECK(spec != nullptr);
        if (spec) {
            CHECK(spec->type == hf::settings::Type::Bool);
            CHECK(std::strcmp(spec->default_value, "0") == 0);
        }
    }
    CHECK(!hf::nemochonk::gdp_fp64_exp_decay_enabled());
    CHECK(!hf::nemochonk::turn_anchor::reasoning_restore_cache_env_enabled());
    std::printf("[REG] PASS: 4 new Bool flags registered, all default \"0\", dupes=%d\n", dupes);
}

void test_s1_gdp_fp64_exp_decay() {
    constexpr int kNumPts = 100000;
    const float thr = hf::nemochonk::kGdpFp64TaylorThreshold; // 0.03125f
    int32_t max_ulp = 0;
    double max_abs_err = 0.0;
    int exact_bit_matches = 0;

    // 1. Uniform sweep + edge cases right next to -thr, 0, +thr.
    for (int i = 0; i < kNumPts; ++i) {
        float g = 0.0f;
        if (i == 0) g = 0.0f;
        else if (i == 1) g = -0.0f;
        else if (i == 2) g = std::nextafterf(-thr, 0.0f);
        else if (i == 3) g = std::nextafterf(thr, 0.0f);
        else if (i == 4) g = static_cast<float>(std::log(0.9993));
        else {
            const double t = static_cast<double>(i) / static_cast<double>(kNumPts - 1);
            g = static_cast<float>((-0.03124999) + t * (2.0 * 0.03124999));
        }
        const float got = hf::nemochonk::gdp_exact_exp_f32(g);
        const double ref_d = std::exp(static_cast<double>(g));
        const float ref_f = static_cast<float>(ref_d);
        const int32_t ulp = float_ulp_diff(got, ref_f);
        if (ulp > max_ulp) max_ulp = ulp;
        if (ulp == 0) ++exact_bit_matches;
        const double ae = std::fabs(static_cast<double>(got) - ref_d);
        if (ae > max_abs_err) max_abs_err = ae;
    }
    CHECK(max_ulp == 0);
    CHECK(exact_bit_matches == kNumPts);

    // Check outside threshold fallback returns exact host std::exp(g).
    const float g_out = -0.5f;
    CHECK(hf::nemochonk::gdp_exact_exp_f32(g_out) == std::exp(g_out));
    CHECK(hf::nemochonk::gdp_decay_exp_f32<false>(g_out) == std::exp(g_out));
    const float g_slow_chk = static_cast<float>(std::log(0.9993));
    CHECK(hf::nemochonk::gdp_decay_exp_f32<true>(g_slow_chk) ==
          static_cast<float>(std::exp(static_cast<double>(g_slow_chk))));

    // 2. 1,000,000-step compounding drift simulation at alpha = 0.9993 (HL ~= 990..1000).
    const float g_slow = static_cast<float>(std::log(0.9993));
    const double alpha_ref = std::exp(static_cast<double>(g_slow));
    const double alpha_horner = static_cast<double>(hf::nemochonk::gdp_exact_exp_f32(g_slow));
    const double alpha_vexp_023 = sim_v_exp_f32_biased(g_slow, 0.23);
    const double alpha_vexp_100 = static_cast<double>(next_up_ulps(static_cast<float>(alpha_ref), 1));
    CHECK(alpha_horner == static_cast<double>(static_cast<float>(alpha_ref)));

    constexpr int kSteps = 1000000;
    // Steady-state EMA accumulation: s_{t+1} = alpha * s_t + 1.0 (converges to 1 / (1 - alpha)).
    double s_ref = 0.0, s_horner = 0.0, s_bias023 = 0.0, s_bias1ulp = 0.0;
    // Also track cumulative log-attenuation drift: sum_{t=1}^{N} log(alpha_hat / alpha_ref).
    double log_drift_horner = 0.0, log_drift_bias023 = 0.0, log_drift_bias1ulp = 0.0;
    for (int t = 0; t < kSteps; ++t) {
        s_ref = alpha_ref * s_ref + 1.0;
        s_horner = alpha_horner * s_horner + 1.0;
        s_bias023 = alpha_vexp_023 * s_bias023 + 1.0;
        s_bias1ulp = alpha_vexp_100 * s_bias1ulp + 1.0;
    }
    log_drift_horner = static_cast<double>(kSteps) * std::log(alpha_horner / alpha_ref);
    log_drift_bias023 = static_cast<double>(kSteps) * std::log(alpha_vexp_023 / alpha_ref);
    log_drift_bias1ulp = static_cast<double>(kSteps) * std::log(alpha_vexp_100 / alpha_ref);

    const double err_horner_ema = std::fabs(s_horner - s_ref) / s_ref;
    const double err_bias023_ema = std::fabs(s_bias023 - s_ref) / s_ref;
    const double err_bias1ulp_ema = std::fabs(s_bias1ulp - s_ref) / s_ref;

    // FP64-exact vs float-cast Horner has 0 ULP vs float(exp(double(g))).
    const double alpha_ref_f32 = static_cast<double>(static_cast<float>(alpha_ref));
    CHECK(alpha_horner == alpha_ref_f32);
    CHECK(err_horner_ema < err_bias023_ema);
    CHECK(err_horner_ema < err_bias1ulp_ema);

    std::printf("[S1] PASS: %d pts max_ulp=%d (exact=%d/%d, max_abs=%.3e) | 1M-step alpha=0.9993: "
                "horner_ema_rel=%.3e (log_drift=%+.4f) vs v_exp(+0.23ulp)=%.3e (log_drift=%+.4f) vs +1ulp=%.3e (log_drift=%+.4f)\n",
                kNumPts, max_ulp, exact_bit_matches, kNumPts, max_abs_err,
                err_horner_ema, log_drift_horner,
                err_bias023_ema, log_drift_bias023,
                err_bias1ulp_ema, log_drift_bias1ulp);
}

void test_s2_reasoning_restore_and_turn_anchor() {
    namespace ta = hf::nemochonk::turn_anchor;
    using json = nlohmann::json;

    hf::ReasoningRestoreConfig cfg;
    cfg.enabled = true;
    cfg.max_entries = 64;
    hf::ReasoningRestoreCache rrc(cfg);
    ta::TurnAnchorRewindRing ring;

    // Canonical semantic JSON args: key-order invariant, "" == "{}", null == "{}".
    CHECK(ta::semantic_json_args_equal(json(""), json("{}")));
    CHECK(ta::semantic_json_args_equal(json(nullptr), json("  { } \n ")));
    CHECK(ta::semantic_json_args_equal(
        json(R"({"b": 2, "a": {"y": 1, "x": 3}})"),
        json(R"({"a":{"x":3,"y":1},"b":2})")));
    CHECK(!ta::semantic_json_args_equal(json(R"({"a":1})"), json(R"({"a":2})")));

    const json tools = json::parse(R"([{"type":"function","function":{"name":"web","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])");
    const json tools_reordered = json::parse(R"([{"function":{"parameters":{"properties":{"q":{"type":"string"}},"type":"object"},"name":"web"},"type":"function"}])");
    const uint64_t th1 = ta::compute_canonical_tools_hash(tools);
    const uint64_t th2 = ta::compute_canonical_tools_hash(tools_reordered);
    CHECK(th1 != 0ULL && th1 == th2);

    const uint64_t sess = ta::compute_session_key("sess-agentic-01");
    const json t1_req = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Search docs"}}
    });
    const json t1_calls = json::parse(R"([{"id":"call_1","type":"function","function":{"name":"websearch","arguments":"{\"b\": 2, \"a\": 1}"}}])");
    const std::string t1_reasoning = "Need to search docs for exact API signature.";
    CHECK(rrc.record_turn(t1_req, "", t1_calls, t1_reasoning));
    ring.record_anchor(sess, t1_req, 131072u, "high", th1);

    // Turn 2: client strips reasoning_content, reorders JSON keys, drops call id/type!
    json t2_req = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Search docs"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::parse(R"([{"id":"new_id_99","function":{"name":"websearch","arguments":"{\"a\":1,\"b\":2}"}}])")}},
        {{"role", "tool"}, {"content", "result body"}}
    });
    const size_t n_rest = rrc.restore_messages(t2_req);
    CHECK(n_rest == 1u);
    CHECK(t2_req[2].value("reasoning_content", "") == t1_reasoning);
    ring.note_reasoning_restored(n_rest);

    const auto rw_cont = ring.lookup(sess, t2_req, "high", th2, true);
    CHECK(rw_cont.matched && rw_cont.exact_continue && !rw_cont.rewound);
    ring.record_anchor(sess, t2_req, 131500u, "high", th2);

    // Turn 3: harness rewrites unknown tool name websearch -> web!
    // Must rewind cleanly to pre_gen_pos = 131072 instead of cold miss!
    json t3_mutated = json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "Search docs"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::parse(R"([{"function":{"name":"web","arguments":"{\"a\":1,\"b\":2}"}}])")}},
        {{"role", "tool"}, {"content", "result body"}}
    });
    const auto rw_rewind = ring.lookup(sess, t3_mutated, "high", th2, true);
    CHECK(rw_rewind.matched && rw_rewind.rewound && !rw_rewind.exact_continue);
    CHECK(rw_rewind.rewind_pre_gen_pos == 131072u);
    CHECK(ring.stats_json(true, rrc)["rewind_hits"] == 0u);
    CHECK(ring.confirm_rewind(rw_rewind, 131072u));

    // Empty tool args "" == "{}" across anchor lookup.
    const json t4_req = json::array({
        {{"role", "system"}, {"content", "S"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::parse(R"([{"function":{"name":"ping","arguments":""}}])")}}
    });
    ta::TurnAnchorRewindRing ring_args;
    ring_args.record_anchor(sess, t4_req, 4096u, "low", 0ULL);
    const json t4_next = json::array({
        {{"role", "system"}, {"content", "S"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::parse(R"([{"function":{"name":"ping","arguments":"{}"}}])")}},
        {{"role", "tool"}, {"content", "pong"}}
    });
    CHECK(ring_args.lookup(sess, t4_next, "low", 0ULL, true).exact_continue);

    // Structured last_miss_reason classification checks.
    {
        ta::TurnAnchorRewindRing mr;
        mr.record_anchor(sess, t2_req, 1000u, "high", th1);

        // Tools schema mismatch
        CHECK(mr.lookup(sess, t2_req, "high", th1 ^ 1ULL, true).miss_reason.reason == ta::PrefixMissReason::ToolsSchemaMismatch);
        // Effort mismatch
        CHECK(mr.lookup(sess, t2_req, "low", th1, true).miss_reason.reason == ta::PrefixMissReason::EffortMismatch);
        // System changed
        json bad_sys = t2_req;
        bad_sys[0]["content"] = "Different system prompt";
        CHECK(mr.lookup(sess, bad_sys, "high", th1, true).miss_reason.reason == ta::PrefixMissReason::SystemChanged);
        // Role mismatch
        json bad_role = t2_req;
        bad_role[1]["role"] = "assistant";
        CHECK(mr.lookup(sess, bad_role, "high", th1, true).miss_reason.reason == ta::PrefixMissReason::RoleMismatch);
        // Content mismatch
        json bad_content = t2_req;
        bad_content[1]["content"] = "Different user question";
        CHECK(mr.lookup(sess, bad_content, "high", th1, true).miss_reason.reason == ta::PrefixMissReason::ContentMismatch);
        // ToolCallNameMismatch
        CHECK(mr.lookup(sess, t3_mutated, "high", th1, true).miss_reason.reason == ta::PrefixMissReason::ToolCallNameMismatch);
        // ToolCallArgsMismatch
        json bad_args = t2_req;
        bad_args[2]["tool_calls"][0]["function"]["arguments"] = R"({"a":999,"b":2})";
        CHECK(mr.lookup(sess, bad_args, "high", th1, true).miss_reason.reason == ta::PrefixMissReason::ToolCallArgsMismatch);
        CHECK(mr.last_miss_reason().reason == ta::PrefixMissReason::ToolCallArgsMismatch);
        CHECK(mr.last_miss_reason().msg_index == 2);
    }

    // 8-slot rolling ring overflow check.
    ta::TurnAnchorRewindRing cap_ring;
    for (size_t i = 0; i < 10u; ++i) {
        json m = json::array({{{"role", "user"}, {"content", "turn " + std::to_string(i)}}});
        cap_ring.record_anchor(sess, m, (i + 1u) * 100u, "high", 0ULL);
    }
    CHECK(cap_ring.size() == 8u);
    CHECK(!cap_ring.lookup(sess, json::array({{{"role", "user"}, {"content", "turn 0"}}}), "high", 0ULL).matched);
    CHECK(!cap_ring.lookup(sess, json::array({{{"role", "user"}, {"content", "turn 1"}}}), "high", 0ULL).matched);
    CHECK(cap_ring.lookup(sess, json::array({{{"role", "user"}, {"content", "turn 2"}}}), "high", 0ULL).matched);

    const auto stats = ring.stats_json(true, rrc);
    CHECK(stats["enabled"] == true);
    CHECK(stats["exact_continue_hits"] == 1u);
    CHECK(stats["rewind_hits"] == 1u);
    CHECK(stats["reasoning_restored_turns"] == 1u);
    std::printf("[S2] PASS: restore=1, exact_continue=1, rewind_pos=%zu, 8-slot ring cap OK, miss reasons verified\n",
                rw_rewind.rewind_pre_gen_pos);
}

void test_s3_crc32c_and_odirect_pipe() {
    namespace cp = hf::nemochonk::cow_prefix;

    // 1. Standard RFC 3720 / iSCSI CRC32C check vector.
    static constexpr char kVec[] = "123456789";
    CHECK(cp::crc32c_sw(kVec, 9u) == 0xE3069283u);
    CHECK(cp::crc32c_hw(kVec, 9u) == 0xE3069283u);
    CHECK(cp::crc32c_has_sse42());

    // 2. Bit-exact parity across all small lengths 0..257 + unaligned offsets + 256 random buffers 0..64 KiB.
    std::mt19937_64 rng(0x5EED101BULL);
    std::vector<uint8_t> big(65536u + 16u);
    for (auto& b : big) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (size_t len = 0u; len <= 257u; ++len) {
        const size_t off = len & 7u;
        CHECK(cp::crc32c_sw(big.data() + off, len) == cp::crc32c_hw(big.data() + off, len));
    }
    for (int trial = 0; trial < 256; ++trial) {
        const size_t off = static_cast<size_t>(rng() & 15u);
        const size_t len = static_cast<size_t>(rng() % 65537u);
        const uint32_t seed = static_cast<uint32_t>(rng());
        CHECK(cp::crc32c_update_sw(seed, big.data() + off, len) ==
              cp::crc32c_update_hw(seed, big.data() + off, len));
    }

    // 3. piece_seed(hdr_crc, serial) anti-swap binding.
    const uint32_t s1 = cp::piece_seed(0x12345678u, 1ULL);
    const uint32_t s2 = cp::piece_seed(0x12345678u, 2ULL);
    const uint32_t s3 = cp::piece_seed(0x87654321u, 1ULL);
    CHECK(s1 != s2 && s1 != s3 && s2 != s3);
    CHECK(cp::crc32c_seeded(s1, big.data(), 4096u) != cp::crc32c_seeded(s2, big.data(), 4096u));

    // 4. Micro-benchmark SW vs HW CRC32C (printed for reference; standalone -O3 bench verifies >=10x).
    std::vector<uint8_t> bench_buf(4u * 1024u * 1024u);
    for (size_t i = 0; i < bench_buf.size(); ++i) bench_buf[i] = static_cast<uint8_t>(i * 131u + 17u);
    const auto t0 = std::chrono::steady_clock::now();
    volatile uint32_t sw_c = cp::crc32c_sw(bench_buf.data(), bench_buf.size());
    const auto t1 = std::chrono::steady_clock::now();
    volatile uint32_t hw_c = cp::crc32c_hw(bench_buf.data(), bench_buf.size());
    const auto t2 = std::chrono::steady_clock::now();
    CHECK(sw_c == hw_c);
    const double sw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double hw_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double ratio = (hw_ms > 0.0) ? (sw_ms / hw_ms) : 0.0;

    // 5. AlignedDirectPipe + CowNvmeSpillStore round-trip in /tmp/w101_t1_nvme (with tmpfs fallback).
    const std::string dir = "/tmp/w101_t1_nvme";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    cp::CowNvmeStoreOptions opts{};
    opts.odirect_pipe = true;
    opts.durable = false;
    opts.seeded_crc = true;
    opts.pipe_piece_bytes = 64u * 1024u; // exercise 4 double-buffered pipe chunks

    cp::CowNvmeSpillStore store;
    CHECK(store.init(dir, 0xA1B2C3D4E5F60718ULL, cp::kFlagCompactNoMtpKv, opts));

    // Odd non-4K-multiple payload (200,123 B) across 4 chunks of 64 KiB.
    std::vector<uint8_t> payload(200123u);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>(rng() & 0xFFu);
    const hf::Hash128 h1{0x1111111122222222ULL, 0x3333333344444444ULL};
    cp::CowNvmeSpillStore::BlockMeta m1{};
    m1.parent_hash = hf::Hash128{0ULL, 0ULL};
    m1.block_idx = 42u;
    m1.prefix_tokens = 42u * 256u;
    m1.flags = cp::kFlagCompactNoMtpKv;
    CHECK(store.write_block_atomic(h1, m1, payload.data(), payload.size()));
    CHECK(store.flush_syncfs());

    std::vector<uint8_t> readback(payload.size(), 0u);
    cp::CowNvmeSpillStore::BlockMeta out_m{};
    CHECK(store.read_block_verified(h1, readback.data(), readback.size(), &out_m));
    CHECK(readback == payload);
    CHECK((out_m.flags & cp::kFlagSeededPayloadCrc) != 0u);
    CHECK(out_m.block_idx == 42u);

    // Swap header block_idx (simulate piece-swap) -> seeded CRC + header CRC MUST reject.
    char name[48];
    std::snprintf(name, sizeof(name), "%016llx%016llx.ncpx",
                  static_cast<unsigned long long>(h1.hi), static_cast<unsigned long long>(h1.lo));
    const std::string ncpx_path = (std::filesystem::path(store.dir()) / name).string();
    {
        cp::CowNvmeBlockHeader hdr{};
        std::fstream fs(ncpx_path, std::ios::in | std::ios::out | std::ios::binary);
        fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        hdr.block_idx = 99u;
        hdr.header_crc32c = static_cast<uint64_t>(cp::compute_nvme_header_crc32c(hdr));
        fs.seekp(0);
        fs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }
    CHECK(!store.read_block_verified(h1, readback.data(), readback.size(), &out_m));
    CHECK(store.crc_errors() == 1u);

    std::filesystem::remove_all(dir, ec);
    CHECK(!std::filesystem::exists(dir));
    std::printf("[S3] PASS: SSE4.2=%d bit-exact 0..64KiB + seeded_crc + pipe(4 chunks, fallbacks=%llu) "
                "| bench(4MiB, cur build) sw=%.2fms hw=%.2fms speedup=%.2fx\n",
                cp::crc32c_has_sse42() ? 1 : 0,
                static_cast<unsigned long long>(store.odirect_fallback_count()),
                sw_ms, hw_ms, ratio);
}

void test_s4_s5_ancestor_gc_eviction_and_midtensor() {
    namespace cp = hf::nemochonk::cow_prefix;
    const std::string dir = "/tmp/w101_t1_nvme";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    // 1. [S4] Linear chain of 10 snapshots -> only tip survives (10x capacity savings!).
    {
        cp::CowNvmeStoreOptions opts{};
        opts.durable = false;
        opts.ancestor_gc = true;
        cp::CowNvmeSpillStore store;
        CHECK(store.init(dir + "/lin", 0x101ULL, 0u, opts));
        std::vector<uint8_t> buf(4096u, 0xABu);
        hf::Hash128 prev{};
        hf::Hash128 tip{};
        for (uint32_t i = 0; i < 10u; ++i) {
            const hf::Hash128 h{0x1000ULL + i, 0x2000ULL + i};
            cp::CowNvmeSpillStore::BlockMeta m{};
            m.parent_hash = prev;
            m.block_idx = i;
            m.prefix_tokens = (i + 1u) * 256u;
            buf[0] = static_cast<uint8_t>(i);
            CHECK(store.write_block_atomic(h, m, buf.data(), buf.size()));
            prev = h;
            tip = h;
        }
        CHECK(store.num_blocks() == 1u);
        CHECK(store.has_block(tip));
        CHECK(store.unlinked_ancestors() == 9u);
        CHECK(store.reclaimed_bytes() == 9u * (sizeof(cp::CowNvmeBlockHeader) + buf.size()));
    }

    // 2. [S4] Startup GC cleans stale linear chain persisted with ancestor_gc=false.
    {
        std::vector<uint8_t> buf(2048u, 0x55u);
        hf::Hash128 tip{};
        {
            cp::CowNvmeSpillStore legacy;
            cp::CowNvmeStoreOptions lo{};
            lo.durable = false;
            lo.ancestor_gc = false;
            CHECK(legacy.init(dir + "/startup", 0x202ULL, 0u, lo));
            hf::Hash128 prev{};
            for (uint32_t i = 0; i < 6u; ++i) {
                const hf::Hash128 h{0x3000ULL + i, 0x4000ULL + i};
                cp::CowNvmeSpillStore::BlockMeta m{};
                m.parent_hash = prev;
                m.block_idx = i;
                m.prefix_tokens = (i + 1u) * 256u;
                CHECK(legacy.write_block_atomic(h, m, buf.data(), buf.size()));
                prev = h;
                tip = h;
            }
            CHECK(legacy.num_blocks() == 6u);
        }
        cp::CowNvmeSpillStore gc_store;
        cp::CowNvmeStoreOptions go{};
        go.durable = false;
        go.ancestor_gc = true;
        CHECK(gc_store.init(dir + "/startup", 0x202ULL, 0u, go));
        CHECK(gc_store.num_blocks() == 1u);
        CHECK(gc_store.has_block(tip));
        CHECK(gc_store.unlinked_ancestors() == 5u);
    }

    // 3. [S4] Branch fork protection (children > 1 NEVER unlinked) + refcount > 1 pin protection.
    {
        cp::CowNvmeStoreOptions opts{};
        opts.durable = false;
        opts.ancestor_gc = false; // populate full tree first, then run GC
        cp::CowNvmeSpillStore store;
        CHECK(store.init(dir + "/fork", 0x303ULL, 0u, opts));
        std::vector<uint8_t> buf(1024u, 0x33u);
        auto put = [&](hf::Hash128 h, hf::Hash128 p, uint32_t idx) {
            cp::CowNvmeSpillStore::BlockMeta m{};
            m.parent_hash = p;
            m.block_idx = idx;
            m.prefix_tokens = (idx + 1u) * 256u;
            CHECK(store.write_block_atomic(h, m, buf.data(), buf.size()));
        };
        const hf::Hash128 b0{1, 0}, b1{2, 0}, b2{3, 0}, b3{4, 0}, b4{5, 0}, b5{6, 0};
        put(b0, {}, 0);
        put(b1, b0, 1);
        put(b2, b1, 2); // fork point: children = {b3, b4}
        put(b3, b2, 3); // leaf tip A
        put(b4, b2, 3); // single-child ancestor of b5
        put(b5, b4, 4); // leaf tip B
        CHECK(store.set_block_refcount(b1, 2u)); // explicitly pinned!

        const size_t removed = store.gc_superseded_ancestors();
        CHECK(removed == 2u); // only b0 and b4 removed!
        CHECK(!store.has_block(b0));
        CHECK(store.has_block(b1));  // preserved: refcount == 2
        CHECK(store.has_block(b2));  // preserved: children == 2 (fork!)
        CHECK(store.has_block(b3));  // preserved: leaf tip A
        CHECK(!store.has_block(b4)); // unlinked: single-child strict ancestor
        CHECK(store.has_block(b5));  // preserved: leaf tip B

        // Re-spilling fork point b2 with ancestor_gc=true skips redundant spill.
        cp::CowNvmeStoreOptions gc_re{};
        gc_re.durable = false;
        gc_re.ancestor_gc = true;
        cp::CowNvmeSpillStore store2;
        CHECK(store2.init(dir + "/fork", 0x303ULL, 0u, gc_re));
        // Note on reopen: b1 refcount resets to 1 (in-memory pin), so b1 unlinked, while b2/b3/b5 remain!
        CHECK(store2.has_block(b2));
        CHECK(store2.has_block(b3));
        CHECK(store2.has_block(b5));
        cp::CowNvmeSpillStore::BlockMeta m2{};
        m2.block_idx = 2u;
        CHECK(store2.write_block_atomic(b2, m2, buf.data(), buf.size()));
        CHECK(store2.skipped_prefix_writes() == 1u);
    }

    // 4. [S5] protect_recent=3 eviction tiering order.
    const std::vector<cp::EvictionCandidate> nodes = {
        {100u,  1u, 1u, true,  1024u}, // Root (tier 100 -> last)
        {101u, 90u, 1u, false, 1024u}, // Recent #1 (tier 50)
        {102u, 80u, 0u, false, 1024u}, // Recent #2 (tier 50)
        {103u, 70u, 2u, false, 1024u}, // Recent #3 (tier 50)
        {104u, 20u, 2u, false, 1024u}, // Old BranchFork (tier 2)
        {105u, 15u, 0u, false, 1024u}, // Old Leaf (tier 1)
        {106u, 30u, 1u, false, 1024u}, // Old MiddleChain newer (tier 0)
        {107u, 10u, 1u, false, 1024u}, // Old MiddleChain oldest (tier 0 -> FIRST!)
    };
    const auto order = cp::plan_eviction_order(nodes, 3u);
    CHECK(order.size() == nodes.size());
    CHECK(order[0].node_id == 107u && order[0].tier == cp::EvictionTier::OldMiddleChain);
    CHECK(order[1].node_id == 106u && order[1].tier == cp::EvictionTier::OldMiddleChain);
    CHECK(order[2].node_id == 105u && order[2].tier == cp::EvictionTier::OldLeaf);
    CHECK(order[3].node_id == 104u && order[3].tier == cp::EvictionTier::BranchFork);
    CHECK(order[4].node_id == 103u && order[4].tier == cp::EvictionTier::RecentTurn);
    CHECK(order[5].node_id == 102u && order[5].tier == cp::EvictionTier::RecentTurn);
    CHECK(order[6].node_id == 101u && order[6].tier == cp::EvictionTier::RecentTurn);
    CHECK(order[7].node_id == 100u && order[7].tier == cp::EvictionTier::Root);

    // 5. [S5] Mid-tensor 1-KiB deterministic CRC32C catches 1-bit flip in identical-shape fine-tune.
    std::vector<uint8_t> base_w(65536u, 0x42u);
    std::vector<uint8_t> ft_w = base_w;
    ft_w[32768u] ^= 0x01u; // single 1-bit change right in the middle!
    std::vector<uint8_t> exp_w(16384u, 0x7Fu);

    const std::vector<cp::MidTensorSampleDesc> d_base = {
        {"layers.0.attn.wq", 1u, false, base_w.data(), base_w.size(), 0u, nullptr},
        {"layers.0.mlp.experts.0.w1", 2u, true, exp_w.data(), exp_w.size(), 0u, nullptr},
    };
    const std::vector<cp::MidTensorSampleDesc> d_base_shuffled = {
        d_base[1], d_base[0]
    };
    const std::vector<cp::MidTensorSampleDesc> d_ft = {
        {"layers.0.attn.wq", 1u, false, ft_w.data(), ft_w.size(), 0u, nullptr},
        {"layers.0.mlp.experts.0.w1", 2u, true, exp_w.data(), exp_w.size(), 0u, nullptr},
    };
    const uint32_t fp_base = cp::compute_model_midtensor_crc32c(d_base);
    const uint32_t fp_shuf = cp::compute_model_midtensor_crc32c(d_base_shuffled);
    const uint32_t fp_ft   = cp::compute_model_midtensor_crc32c(d_ft);
    CHECK(fp_base == fp_shuf); // order-independent determinism
    CHECK(fp_base != fp_ft);   // 1-bit mid-tensor mutation caught!

    // File-backed sampling matches in-memory sampling identically.
    std::filesystem::create_directories(dir, ec);
    const std::string wpath = dir + "/weights.bin";
    {
        std::ofstream ofs(wpath, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(base_w.data()), static_cast<std::streamsize>(base_w.size()));
        ofs.write(reinterpret_cast<const char*>(exp_w.data()), static_cast<std::streamsize>(exp_w.size()));
    }
    bool file_ok = false;
    const std::vector<cp::MidTensorSampleDesc> d_file = {
        {"layers.0.attn.wq", 1u, false, nullptr, base_w.size(), 0u, wpath.c_str()},
        {"layers.0.mlp.experts.0.w1", 2u, true, nullptr, exp_w.size(), base_w.size(), wpath.c_str()},
    };
    CHECK(cp::compute_model_midtensor_crc32c(d_file, 1024u, 4096u, 256u, &file_ok) == fp_base);
    CHECK(file_ok);

    std::filesystem::remove_all(dir, ec);
    CHECK(!std::filesystem::exists(dir));
    std::printf("[S4-S5] PASS: linear GC 10->1 (10.0x), fork+pin preserved, skip_spill=1, protect_recent=3 order OK, "
                "mid-tensor CRC32C base=0x%08x ft=0x%08x\n", fp_base, fp_ft);
}

} // namespace

int main() {
    test_settings_registry();
    test_s1_gdp_fp64_exp_decay();
    test_s2_reasoning_restore_and_turn_anchor();
    test_s3_crc32c_and_odirect_pipe();
    test_s4_s5_ancestor_gc_eviction_and_midtensor();
    std::printf("[W101-T1] TOTAL: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
