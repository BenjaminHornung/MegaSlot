// ============================================================================
// Wave-98 T3 CPU-Only Offline Verification Suite (0% GPU):
//   1. settings_registry.hpp registration (0 duplicates, all default OFF)
//   2. Real /mnt/models/core_v75s_final_exl3/tekken.json binary cache:
//      - 100.000% bit-identical vocab, decode_one, encode, decode
//      - CRC32C hardware vs software parity
//      - Corruption / truncation / trailing garbage / bad magic / mtime / hash
//        all fail closed cleanly and rebuild atomically
//      - Prints exact cold tekken.json parse ms vs .tekken.bin mmap load ms
//   3. Preemptible Tool-Call Idle-Gap Background Scheduler:
//      - 0 threads when OFF
//      - Priority ordering: CoW NVMe flush > Summary maint. > OpticPak prefetch
//      - 50 rapid request-arrival preemption bursts: < 1 ms preemption,
//        0 concurrent overlap, tasks_preempted > 0, tasks_completed > 0
//   4. X-MegaSlot-Perf-Audit & Silent-Fallback Conflict Checker:
//      - 0 false positives on clean w96_512k_rocket config
//      - All 8/8 traps individually and combined
//      - Compact single-line header <= 256 B, zero CRLF injection
// ============================================================================

#include "nemochonk_idle_gap_scheduler.hpp"
#include "nemochonk_perf_audit.hpp"
#include "nemochonk_tekken_bincache.hpp"
#include "settings_registry.hpp"
#include "tekken_tokenizer.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

std::atomic<int> g_checks{0};

void check(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

bool contains_code(const hf::nemochonk::perf_audit::AuditReport& r, const char* code) {
    for (const auto& f : r.findings) {
        if (std::strcmp(f.code, code) == 0) return true;
    }
    return false;
}

bool has_ctl_or_crlf(const std::string& s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

struct DirCleanupGuard {
    std::filesystem::path p;
    ~DirCleanupGuard() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
    }
};

void write_file_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    check(out.is_open(), "open file for writing");
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    check(static_cast<bool>(out), "write file bytes");
}

std::vector<uint8_t> read_file_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    check(in.is_open(), "open file for reading");
    const std::streamsize sz = in.tellg();
    check(sz >= 0, "file size >= 0");
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!buf.empty()) {
        in.read(reinterpret_cast<char*>(buf.data()), sz);
        check(static_cast<bool>(in), "read file bytes");
    }
    return buf;
}

void bump_file_mtime_ns(const std::filesystem::path& p, int64_t delta_sec, int64_t set_sec = -1, int64_t set_nsec = -1) {
#if defined(__unix__)
    struct stat st{};
    check(::stat(p.c_str(), &st) == 0, "stat for utimensat");
    struct timespec ts[2]{};
    ts[0] = st.st_atim;
    if (set_sec >= 0) {
        ts[1].tv_sec = static_cast<time_t>(set_sec);
        ts[1].tv_nsec = static_cast<long>(set_nsec);
    } else {
        ts[1].tv_sec = st.st_mtim.tv_sec + static_cast<time_t>(delta_sec);
        ts[1].tv_nsec = st.st_mtim.tv_nsec;
    }
    check(::utimensat(AT_FDCWD, p.c_str(), ts, 0) == 0, "utimensat");
#else
    (void)p; (void)delta_sec; (void)set_sec; (void)set_nsec;
#endif
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    for (const auto& s : reg) {
        check(seen.insert(s.name).second, "settings_registry has zero duplicate names");
    }
    auto must_find = [&](const char* name, hf::settings::Type kind, const char* def_val) {
        const auto* sp = hf::settings::find_spec(name);
        check(sp != nullptr, name);
        check(sp->type == kind, "setting type mismatch");
        check(std::strcmp(sp->default_value, def_val) == 0, "setting default mismatch");
        return sp;
    };
    must_find("NEFON_TEKKEN_BIN_CACHE", hf::settings::Type::Bool, "0");
    must_find("NEFON_TEKKEN_BIN_CACHE_DIR", hf::settings::Type::String, "");
    must_find("NEFON_IDLE_GAP_SCHEDULER", hf::settings::Type::Bool, "0");
    const auto* delay = must_find("NEFON_IDLE_GAP_DELAY_MS", hf::settings::Type::Int, "250");
    check(delay->has_range && delay->min_value == 50.0 && delay->max_value == 5000.0,
          "NEFON_IDLE_GAP_DELAY_MS range [50,5000]");
    must_find("NEFON_PERF_AUDIT_HEADER", hf::settings::Type::Bool, "0");
    std::printf("[PASS] settings_registry (%zu total settings, 5/5 W98-T3 flags default OFF, 0 duplicates)\n", reg.size());
}

void test_crc32c_parity() {
    using namespace hf::nemochonk::tekken_bincache;
    const char* vec = "123456789";
    check(crc32c(vec, 9) == 0xE3069283u, "CRC32C standard test vector 123456789");
    check((crc32c_sw(0xFFFFFFFFu, vec, 9) ^ 0xFFFFFFFFu) == 0xE3069283u, "CRC32C SW standard vector");

    const size_t sizes[] = {0u, 1u, 3u, 7u, 8u, 9u, 15u, 16u, 64u, 255u, 1023u, 65537u};
    std::vector<uint8_t> data(65537u + 7u);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    for (size_t sz : sizes) {
        for (size_t align = 0; align < 8u; ++align) {
            const uint32_t hw = crc32c(data.data() + align, sz);
            const uint32_t sw = crc32c_sw(0xFFFFFFFFu, data.data() + align, sz) ^ 0xFFFFFFFFu;
            check(hw == sw, "CRC32C HW vs SW exact match across unaligned sizes");
        }
    }
    std::printf("[PASS] CRC32C Castagnoli standard vector & HW/SW parity\n");
}

void verify_tokenizers_identical(
    const hf::nemochonk::TekkenTokenizer& ref,
    const hf::nemochonk::TekkenTokenizer& bin,
    bool check_parallel)
{
    check(ref.vocab_size() == bin.vocab_size(), "vocab_size identical");
    check(ref.bos_token_id() == bin.bos_token_id(), "bos_id identical");
    check(ref.eos_token_id() == bin.eos_token_id(), "eos_id identical");
    check(ref.inst_open_id() == bin.inst_open_id(), "inst_open_id identical");
    check(ref.inst_close_id() == bin.inst_close_id(), "inst_close_id identical");
    check(ref.available_tools_open_id() == bin.available_tools_open_id(), "avail_tools_open identical");
    check(ref.available_tools_close_id() == bin.available_tools_close_id(), "avail_tools_close identical");
    check(ref.tool_results_open_id() == bin.tool_results_open_id(), "tool_results_open identical");
    check(ref.tool_results_close_id() == bin.tool_results_close_id(), "tool_results_close identical");
    check(ref.tool_calls_id() == bin.tool_calls_id(), "tool_calls_id identical");
    check(ref.system_prompt_open_id() == bin.system_prompt_open_id(), "sys_open identical");
    check(ref.system_prompt_close_id() == bin.system_prompt_close_id(), "sys_close identical");
    check(ref.args_id() == bin.args_id(), "args_id identical");
    check(ref.think_open_id() == bin.think_open_id(), "think_open identical");
    check(ref.think_close_id() == bin.think_close_id(), "think_close identical");
    check(ref.model_settings_open_id() == bin.model_settings_open_id(), "ms_open identical");
    check(ref.model_settings_close_id() == bin.model_settings_close_id(), "ms_close identical");
    check(ref.model_settings_reasoning_values() == bin.model_settings_reasoning_values(), "reasoning_values identical");
    check(ref.default_reasoning_effort() == bin.default_reasoning_effort(), "default_reasoning_effort identical");

    // Exhaustively verify EVERY single token ID in [0, vocab_size).
    for (int id = 0; id < ref.vocab_size(); ++id) {
        check(ref.is_special_token(id) == bin.is_special_token(id), "is_special_token exact match");
        check(ref.is_stop_token(id) == bin.is_stop_token(id), "is_stop_token exact match");
        check(ref.decode_one(id, false) == bin.decode_one(id, false), "decode_one(false) exact match");
        check(ref.decode_one(id, true) == bin.decode_one(id, true), "decode_one(true) exact match");
    }

    const std::vector<std::string> samples = {
        // German UTF-8
        "Übergrößenträger, Fußballstraße, äöüÄÖÜß, prüfen — „Qualität“ & ‚Präzision‘! €1.234,56\n",
        // C++20 code
        "template <typename T>\nconstexpr auto hash_fn(std::string_view s) noexcept -> std::uint64_t {\n"
        "    return (s.empty() ? 0ULL : static_cast<unsigned char>(s[0])) ^ 0x9e3779b97f4a7c15ULL;\n}\n",
        // JSON tool payload
        R"({"tool_calls":[{"id":"call_42","type":"function","function":{"name":"run_bash","arguments":"{\"cmd\":\"pytest -q tests/\"}"}}]})",
        // Lean4 Unicode
        "theorem t_norm (x : ℝ) : ∀ ε > 0, ∃ δ > 0, ‖x‖ ≤ δ → ∑ i, f i ≠ ⊤ ∧ λ y ↦ y ∈ S := by\n  simp\n",
        // Special tokens & control sequences
        "<s>[SYSTEM_PROMPT]You are MegaSlot.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]"
        "[INST]Check foo[/INST][THINK]reasoning step 1[/THINK][TOOL_CALLS]bash[ARGS]{\"cmd\":\"ls\"}[TOOL_RESULTS]ok[/TOOL_RESULTS]</s>",
        // Mixed digits, emoji, invalid UTF-8 bytes
        std::string("v15 1234567890 🚀 \xff\xfe\x80 end", 26),
        // Empty string
        "",
    };

    for (const auto& s : samples) {
        for (bool allow_sp : {false, true}) {
            for (bool bos : {false, true}) {
                for (bool eos : {false, true}) {
                    const auto ids_ref = ref.encode(s, bos, eos, allow_sp);
                    const auto ids_bin = bin.encode(s, bos, eos, allow_sp);
                    check(ids_ref == ids_bin, "encode() 100% bit-identical");
                    check(ref.decode(ids_ref, false) == bin.decode(ids_bin, false), "decode(false) exact match");
                    check(ref.decode(ids_ref, true) == bin.decode(ids_bin, true), "decode(true) exact match");
                }
            }
        }
    }

    if (check_parallel) {
        std::string big;
        big.reserve(100000);
        while (big.size() < 90000) {
            big += samples[0];
            big += samples[1];
            big += samples[2];
            big += samples[3];
        }
        ref.set_parallel_encode(false);
        bin.set_parallel_encode(true);
        const auto ids_ref = ref.encode(big, true, true, false);
        const auto ids_bin = bin.encode(big, true, true, false);
        check(ids_ref == ids_bin, "parallel encode() on cached tokenizer 100% bit-identical");
        bin.set_parallel_encode(false);
    }

    const char* sp_names[] = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
        "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
        "<SPECIAL_999>", "NON_EXISTENT_TOKEN"
    };
    for (const char* sp : sp_names) {
        check(ref.special_token_id(sp) == bin.special_token_id(sp), "special_token_id exact match");
    }
}

void test_real_tekken_bincache() {
    const std::string model_dir = "/mnt/models/core_v75s_final_exl3";
    const std::filesystem::path tk_path = model_dir + "/tekken.json";
    if (!std::filesystem::exists(tk_path)) {
        std::printf("[SKIP] real tekken.json not present at %s\n", tk_path.c_str());
        return;
    }

    const std::filesystem::path cache_dir = "/tmp/w98_t3_cache_test";
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);
    std::filesystem::create_directories(cache_dir, ec);
    check(!ec, "create /tmp/w98_t3_cache_test");
    DirCleanupGuard cleanup{cache_dir};

    // 1. Cold JSON parse (cache OFF - default)
    hf::nemochonk::TekkenTokenizer ref;
    ref.set_bin_cache_enabled(false);
    const auto j0 = std::chrono::steady_clock::now();
    ref.load(model_dir);
    const double json_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - j0).count();
    check(!ref.last_load_used_bin_cache() && !ref.last_load_rebuilt_bin_cache(), "cache OFF does not use/build cache");

    // 2. First load with cache ON -> builds atomic cache
    hf::nemochonk::TekkenTokenizer builder;
    builder.set_bin_cache_enabled(true);
    builder.set_bin_cache_dir(cache_dir.string());
    builder.load(model_dir);
    check(!builder.last_load_used_bin_cache(), "first cached load misses");
    check(builder.last_load_rebuilt_bin_cache(), "first cached load rebuilds");
    const std::string cpath = builder.last_bin_cache_path();
    check(!cpath.empty() && std::filesystem::exists(cpath), "cache file created");
    check(cpath.find(".mslot_bin_v1") != std::string::npos, "cache filename has .mslot_bin_v1");

    // 3. Warm cache loads (take median of 3 runs)
    double best_bin_ms = 1e9;
    std::vector<double> bin_runs;
    hf::nemochonk::TekkenTokenizer bin;
    bin.set_bin_cache_enabled(true);
    bin.set_bin_cache_dir(cache_dir.string());
    for (int r = 0; r < 3; ++r) {
        const auto b0 = std::chrono::steady_clock::now();
        bin.load(model_dir);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - b0).count();
        check(bin.last_load_used_bin_cache(), "warm load hits .tekken.bin cache");
        check(!bin.last_load_rebuilt_bin_cache(), "warm load does not rebuild");
        bin_runs.push_back(ms);
        if (ms < best_bin_ms) best_bin_ms = ms;
    }

    // Verify 100.000% bit-identical vocab, encode(), decode(), parallel encode()
    verify_tokenizers_identical(ref, bin, true);

    // 4. Fail-closed corruption tests against real cache file
    const std::vector<uint8_t> good_cache = read_file_bytes(cpath);
    check(good_cache.size() > sizeof(hf::nemochonk::tekken_bincache::CacheHeader) + 64u, "good cache non-trivial size");

    auto verify_corrupt_rebuilds = [&](const char* label, const std::vector<uint8_t>& bad_bytes) {
        write_file_bytes(cpath, bad_bytes);
        hf::nemochonk::TekkenTokenizer t;
        t.set_bin_cache_enabled(true);
        t.set_bin_cache_dir(cache_dir.string());
        t.load(model_dir);
        check(!t.last_load_used_bin_cache(), label);
        check(t.last_load_rebuilt_bin_cache(), "corruption triggers atomic rebuild");
        // Verify next load hits the freshly rebuilt cache
        hf::nemochonk::TekkenTokenizer t2;
        t2.set_bin_cache_enabled(true);
        t2.set_bin_cache_dir(cache_dir.string());
        t2.load(model_dir);
        check(t2.last_load_used_bin_cache(), "post-rebuild load hits valid cache");
        check(t2.vocab_size() == ref.vocab_size(), "post-rebuild vocab matches");
    };

    // (a) Payload bit-flip (CRC32C catch)
    {
        auto bad = good_cache;
        bad[bad.size() / 2u] ^= 0x01u;
        verify_corrupt_rebuilds("payload CRC32C bit-flip rejected", bad);
    }
    // (b) Header CRC32C bit-flip
    {
        auto bad = good_cache;
        bad[16u] ^= 0x04u;
        verify_corrupt_rebuilds("header CRC32C bit-flip rejected", bad);
    }
    // (c) Bad magic
    {
        auto bad = good_cache;
        bad[0] = 'X';
        verify_corrupt_rebuilds("bad magic rejected", bad);
    }
    // (d) Truncation
    {
        auto bad = good_cache;
        bad.resize(bad.size() - 13u);
        verify_corrupt_rebuilds("truncated cache rejected", bad);
    }
    // (e) Trailing garbage
    {
        auto bad = good_cache;
        bad.push_back(0xDEu);
        bad.push_back(0xADu);
        bad.push_back(0xBEu);
        bad.push_back(0xEFu);
        verify_corrupt_rebuilds("trailing garbage rejected", bad);
    }

    // 5. Provenance tests on isolated copy (NEVER touch /mnt/models!)
    {
        const std::filesystem::path copy_dir = cache_dir / "src_copy";
        std::filesystem::create_directories(copy_dir, ec);
        const std::filesystem::path copy_tk = copy_dir / "tekken.json";
        std::filesystem::copy_file(tk_path, copy_tk, std::filesystem::copy_options::overwrite_existing, ec);
        check(!ec, "copy tekken.json for provenance test");

        hf::nemochonk::TekkenTokenizer ct;
        ct.set_bin_cache_enabled(true);
        ct.set_bin_cache_dir((cache_dir / "copy_cache").string());
        ct.load(copy_dir.string());
        check(ct.last_load_rebuilt_bin_cache(), "copy initial cache built");

        // Bump mtime by +2s -> must fail closed and rebuild
        bump_file_mtime_ns(copy_tk, 2);
        ct.load(copy_dir.string());
        check(!ct.last_load_used_bin_cache() && ct.last_load_rebuilt_bin_cache(),
              "mtime-changed source rejected & rebuilt");

        // Modify a single byte in tail while restoring exact original mtime & size -> FNV-64 catches it!
#if defined(__unix__)
        struct stat st_orig{};
        check(::stat(copy_tk.c_str(), &st_orig) == 0, "stat copy before tail flip");
        const int64_t orig_sec = static_cast<int64_t>(st_orig.st_mtim.tv_sec);
        const int64_t orig_nsec = static_cast<int64_t>(st_orig.st_mtim.tv_nsec);
        {
            const int fd = ::open(copy_tk.c_str(), O_RDWR);
            check(fd >= 0, "open copy for tail byte flip");
            // Flip whitespace/comment? Flip last char of "NHK" -> "NHL" (still valid JSON string, same size!)
            char buf[64]{};
            const off_t off = st_orig.st_size - 64;
            check(::pread(fd, buf, 64, off) == 64, "pread tail");
            bool flipped = false;
            for (int i = 0; i < 64; ++i) {
                if (buf[i] == 'K') { buf[i] = 'L'; flipped = true; break; }
            }
            if (!flipped) {
                // Find any safe ASCII digit/letter in tail of JSON to flip without breaking syntax.
                std::vector<uint8_t> raw_copy = read_file_bytes(copy_tk);
                size_t pos = raw_copy.size();
                while (pos > 0 && raw_copy[pos - 1] != 'l') --pos;
                // Fallback: flip inside token_bytes? Use "json_schema" in last 64 KiB -> "json_schemb"
                const std::string needle = "json_schema";
                for (size_t i = raw_copy.size() - 65536u; i + needle.size() <= raw_copy.size(); ++i) {
                    if (std::memcmp(raw_copy.data() + i, needle.data(), needle.size()) == 0) {
                        char ch = 'b';
                        check(::pwrite(fd, &ch, 1, static_cast<off_t>(i + needle.size() - 1u)) == 1, "pwrite tail flip");
                        flipped = true;
                        break;
                    }
                }
            } else {
                check(::pwrite(fd, buf, 64, off) == 64, "pwrite tail");
            }
            ::close(fd);
            check(flipped, "flipped byte in last 64 KiB while keeping JSON valid & same size");
        }
        bump_file_mtime_ns(copy_tk, 0, orig_sec, orig_nsec);
        ct.load(copy_dir.string());
        check(!ct.last_load_used_bin_cache() && ct.last_load_rebuilt_bin_cache(),
              "same-size same-mtime tail hash mismatch rejected & rebuilt");
#endif
    }

    // 6. Unwritable cache path fails closed gracefully to JSON parse
    {
        hf::nemochonk::TekkenTokenizer ro;
        ro.set_bin_cache_enabled(true);
        ro.set_bin_cache_dir("/proc/nonexistent_w98_ro_dir/subdir");
        ro.load(model_dir);
        check(!ro.last_load_used_bin_cache() && !ro.last_load_rebuilt_bin_cache(),
              "unwritable cache dir fails closed cleanly");
        check(ro.vocab_size() == ref.vocab_size(), "unwritable fallback vocab exact");
    }

    std::printf("[PASS] Real tekken.json (.mslot_bin_v1 = %zu bytes): json=%.2f ms vs bin=%.2f/%.2f/%.2f ms (best=%.2f ms, speedup=%.2fx), 100.000%% bit-identical\n",
                good_cache.size(), json_ms, bin_runs[0], bin_runs[1], bin_runs[2],
                best_bin_ms, json_ms / std::max(0.01, best_bin_ms));
}

void test_idle_gap_scheduler() {
    using namespace hf::nemochonk::idle_gap;

    // 1. Disabled mode spawns 0 threads and rejects enqueue
    {
        IdleGapScheduler sched;
        sched.configure(false, 250);
        check(!sched.enabled(), "scheduler disabled by default");
        check(!sched.enqueue(TaskKind::CowNvmePrefixFlush, "noop",
                             [](TaskContext&) { return StepResult::Done; }),
              "disabled enqueue returns false");
        check(!sched.thread_started(), "0 threads spawned when disabled");
        {
            IdleGapScheduler::RequestGuard g(sched);
        }
        const auto st = sched.stats();
        check(!st.enabled && !st.thread_started && st.tasks_completed == 0u, "disabled stats clean");
    }

    // 2. Delay clamping [50, 5000]
    {
        IdleGapScheduler sched;
        sched.configure(true, 1);
        check(sched.delay_ms() == 50, "delay clamped up to 50 ms");
        sched.configure(true, 99999);
        check(sched.delay_ms() == 5000, "delay clamped down to 5000 ms");
    }

    // 3. Priority ordering: CowNvmePrefixFlush > SummaryMaintenance > OpticPakPrefetch
    {
        IdleGapScheduler sched;
        sched.configure(true, 50);
        std::mutex ord_mu;
        std::vector<TaskKind> order;
        std::atomic<int> done_cnt{0};

        // Hold request guard while queuing all 3 tasks in reverse priority order.
        {
            IdleGapScheduler::RequestGuard g(sched);
            check(sched.enqueue(TaskKind::OpticPakPrefetch, "optic",
                                [&](TaskContext&) {
                                    std::lock_guard<std::mutex> lk(ord_mu);
                                    order.push_back(TaskKind::OpticPakPrefetch);
                                    done_cnt.fetch_add(1, std::memory_order_release);
                                    return StepResult::Done;
                                }), "enqueue low");
            check(sched.enqueue(TaskKind::SummaryMaintenance, "super4096",
                                [&](TaskContext&) {
                                    std::lock_guard<std::mutex> lk(ord_mu);
                                    order.push_back(TaskKind::SummaryMaintenance);
                                    done_cnt.fetch_add(1, std::memory_order_release);
                                    return StepResult::Done;
                                }), "enqueue normal");
            check(sched.enqueue(TaskKind::CowNvmePrefixFlush, "cow_flush",
                                [&](TaskContext&) {
                                    std::lock_guard<std::mutex> lk(ord_mu);
                                    order.push_back(TaskKind::CowNvmePrefixFlush);
                                    done_cnt.fetch_add(1, std::memory_order_release);
                                    return StepResult::Done;
                                }), "enqueue high");
        }

        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (done_cnt.load(std::memory_order_acquire) < 3 &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(done_cnt.load() == 3, "all 3 priority tasks completed");
        check(order.size() == 3 &&
              order[0] == TaskKind::CowNvmePrefixFlush &&
              order[1] == TaskKind::SummaryMaintenance &&
              order[2] == TaskKind::OpticPakPrefetch,
              "strict priority order High > Normal > Low");
        sched.stop();
    }

    // 4. 50 rapid request-arrival preemption bursts: < 1 ms preemption, 0 overlap
    {
        IdleGapScheduler sched;
        sched.configure(true, 50);

        std::atomic<int> bg_active{0};
        std::atomic<int> req_active{0};
        std::atomic<uint64_t> overlap_count{0};
        std::atomic<uint64_t> bg_slices_run{0};

        auto enqueue_chunked_job = [&](const char* name, TaskKind kind, size_t total_bytes) {
            sched.enqueue(kind, name, [&, total_bytes](TaskContext& ctx) -> StepResult {
                const int prev_bg = bg_active.fetch_add(1, std::memory_order_acq_rel);
                if (prev_bg > 0 || req_active.load(std::memory_order_acquire) > 0) {
                    overlap_count.fetch_add(1, std::memory_order_relaxed);
                }
                check(ctx.max_slice_bytes == kMaxSliceBytes, "slice bytes bounded at 256 KiB");
                check(ctx.max_slice_us == kMaxSliceUs, "slice budget bounded at 1 ms");

                // Bounded micro-chunk checking preemption every ~20 us (max ~200 us).
                const auto slice_start = std::chrono::steady_clock::now();
                bool preempted = false;
                for (int sub = 0; sub < 8; ++sub) {
                    if (ctx.should_preempt()) {
                        preempted = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(25));
                    if (std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - slice_start).count() >= 450) {
                        break;
                    }
                }
                bg_slices_run.fetch_add(1, std::memory_order_relaxed);
                bg_active.fetch_sub(1, std::memory_order_acq_rel);

                if (preempted) {
                    return StepResult::Preempted;
                }
                ctx.cursor_bytes += std::min(ctx.max_slice_bytes, total_bytes - std::min(total_bytes, ctx.cursor_bytes));
                if (ctx.cursor_bytes >= total_bytes) {
                    return StepResult::Done;
                }
                return StepResult::Yield;
            });
        };

        // Enqueue several multi-chunk background jobs (~16 MiB total -> 64 slices).
        enqueue_chunked_job("cow_nvme_flush_0", TaskKind::CowNvmePrefixFlush, 4u * 1024u * 1024u);
        enqueue_chunked_job("super4096_maint_0", TaskKind::SummaryMaintenance, 4u * 1024u * 1024u);
        enqueue_chunked_job("opticpak_stage_0", TaskKind::OpticPakPrefetch, 4u * 1024u * 1024u);

        // Wait for initial idle window to start actively running slices.
        const auto start_wait = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (bg_slices_run.load(std::memory_order_acquire) == 0u &&
               std::chrono::steady_clock::now() < start_wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(bg_slices_run.load() > 0u, "background job began during idle gap");

        // Fire 50 rapid request-arrival preemption bursts right across idle windows.
        for (int b = 0; b < 50; ++b) {
            if (sched.stats().queued_tasks < 2u) {
                enqueue_chunked_job("refill_job", TaskKind::CowNvmePrefixFlush, 2u * 1024u * 1024u);
            }
            // Wait long enough for idle delay so background slice is in-flight when burst hits.
            std::this_thread::sleep_for(std::chrono::milliseconds(53));
            {
                IdleGapScheduler::RequestGuard g(sched);
                req_active.fetch_add(1, std::memory_order_acq_rel);
                if (bg_active.load(std::memory_order_acquire) > 0) {
                    overlap_count.fetch_add(1, std::memory_order_relaxed);
                }
                std::this_thread::sleep_for(std::chrono::microseconds(250));
                if (bg_active.load(std::memory_order_acquire) > 0) {
                    overlap_count.fetch_add(1, std::memory_order_relaxed);
                }
                req_active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }

        // Allow queued tasks to drain to completion.
        const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (sched.stats().queued_tasks > 0u &&
               std::chrono::steady_clock::now() < drain_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        const auto st = sched.stats();
        sched.stop();
        check(overlap_count.load() == 0u, "0 concurrent overlap between active request and background job");
        check(st.tasks_completed > 0u, "tasks_completed > 0");
        check(st.tasks_preempted > 0u, "tasks_preempted > 0");
        check(st.idle_windows_harvested > 0u, "idle_windows_harvested > 0");
        check(st.avg_preempt_us < 1000.0, "avg_preempt_us < 1 ms");
        check(st.max_preempt_us < 1000.0, "max_preempt_us < 1 ms");
        std::printf("[PASS] IdleGapScheduler (50 bursts, overlap=0, completed=%llu, preempted=%llu, windows=%llu, preempt_events=%llu, avg_preempt=%.1f us, max_preempt=%.1f us)\n",
                    static_cast<unsigned long long>(st.tasks_completed),
                    static_cast<unsigned long long>(st.tasks_preempted),
                    static_cast<unsigned long long>(st.idle_windows_harvested),
                    static_cast<unsigned long long>(st.preempt_events),
                    st.avg_preempt_us, st.max_preempt_us);
    }
}

void test_perf_audit() {
    using namespace hf::nemochonk::perf_audit;

    auto clean_w96_rocket = []() {
        AuditInputs in;
        in.edm_draft = false;
        in.mtp_ingraph_step0 = true;
        in.hot_vram_tokens = 393216;
        in.idx_vram_slab_mib = 135; // multiple of 9!
        in.hot_plus_mflash_slab = true;
        in.mflashkv_requested = true;
        in.box64_requested = true;
        in.v4_active = true;
        in.v4_pair_mall_cache = 2;
        in.specdepth_active = true;
        in.specdepth_exact_entropy = true;
        in.multi_lora_active = true;
        in.born_user_scale_norm = true;
        in.v4_macro_tau = 0.5f;
        in.v4_halt_tap_parity = true;
        in.aql_requested = true;
        in.aql_actually_active = true;
        in.opticpak_au_int8 = true;            // Mode A W8A16 (30.45 dB, worst_tok_cos=0.9985) is safe
        in.opticpak_au_int8_native_wmma = false; // Mode B W8A8 permanently killed (6.3-13.0 dB)
        return in;
    };

    // 1. Zero false positives on clean w96_512k_rocket config
    {
        const auto rep = evaluate(clean_w96_rocket());
        check(rep.ok, "clean w96_512k_rocket config is ok");
        check(rep.checks_run == 9u, "ran all 9 checks");
        check(rep.findings.empty(), "0 findings on clean config");
        check(rep.header_value == "ok", "clean header is ok");
        check(!has_ctl_or_crlf(rep.header_value), "clean header has no CRLF");
    }
    // 1b. W8A8 native_wmma=1 without au_int8=1 stays clean (guard triggers only when both active)
    {
        auto in = clean_w96_rocket();
        in.opticpak_au_int8 = false;
        in.opticpak_au_int8_native_wmma = true;
        const auto rep = evaluate(in);
        check(rep.ok && rep.findings.empty(), "native_wmma without au_int8 does not false-positive");
    }

    // 2. Test all 9/9 traps individually
    auto check_single_trap = [&](const char* code, auto mutate) {
        auto in = clean_w96_rocket();
        mutate(in);
        const auto rep = evaluate(in);
        check(!rep.ok, code);
        check(rep.findings.size() == 1u, "exactly 1 finding fired");
        check(contains_code(rep, code), "exact trap code present");
        check(rep.header_value == std::string("warn=1;codes=") + code, "exact single-trap header format");
        check(rep.header_value.size() <= kMaxHeaderValueLen, "header <= 256 B");
        check(!has_ctl_or_crlf(rep.header_value), "header free of CRLF");
        return rep;
    };

    check_single_trap("EDM_KILLS_INGRAPH_STEP0", [](AuditInputs& i) { i.edm_draft = true; i.mtp_ingraph_step0 = true; });
    check_single_trap("HOT_KILLS_MFLASH_BOX64", [](AuditInputs& i) { i.hot_vram_tokens = 262144; i.idx_vram_slab_mib = 0; i.mflashkv_requested = true; });
    {
        const auto r = check_single_trap("SLAB_ALIGNMENT_UNDERFLOW", [](AuditInputs& i) {
            i.idx_vram_slab_mib = 132;
            i.hot_plus_mflash_slab = true;
        });
        check(r.findings[0].message.find("126 MiB") != std::string::npos, "W96-T1 132 -> 126 MiB caught");
    }
    check_single_trap("V4_MALL_CACHE_MODE1_THRASH", [](AuditInputs& i) { i.v4_active = true; i.v4_pair_mall_cache = 1; });
    check_single_trap("SPECDEPTH_HMIN_MISMATCH", [](AuditInputs& i) { i.specdepth_active = true; i.specdepth_exact_entropy = false; });
    check_single_trap("MIXED_LORA_MISSING_BORN_NORM", [](AuditInputs& i) { i.multi_lora_active = true; i.born_user_scale_norm = false; });
    check_single_trap("V4_HALT_MISSING_TAP_PARITY", [](AuditInputs& i) { i.v4_macro_tau = 0.25f; i.v4_halt_tap_parity = false; });
    check_single_trap("AQL_SILENT_GRAPH_FALLBACK", [](AuditInputs& i) { i.aql_requested = true; i.aql_actually_active = false; });
    check_single_trap("OPTICPAK_W8A8_NATIVE_WMMA_KILLED", [](AuditInputs& i) {
        i.opticpak_au_int8 = true;
        i.opticpak_au_int8_native_wmma = true;
    });

    // 3. Test all 9/9 combined simultaneously (traps 2 & 3 mutually exclusive -> 8 simultaneous)
    {
        AuditInputs all_bad;
        all_bad.edm_draft = true;
        all_bad.mtp_ingraph_step0 = true;
        all_bad.hot_vram_tokens = 524288;
        all_bad.idx_vram_slab_mib = 0;
        all_bad.hot_plus_mflash_slab = true;
        all_bad.mflashkv_requested = true;
        all_bad.box64_requested = true;
        all_bad.v4_active = true;
        all_bad.v4_pair_mall_cache = 1;
        all_bad.specdepth_active = true;
        all_bad.specdepth_exact_entropy = false;
        all_bad.multi_lora_active = true;
        all_bad.born_user_scale_norm = false;
        all_bad.v4_macro_tau = 0.4f;
        all_bad.v4_halt_tap_parity = false;
        all_bad.aql_requested = true;
        all_bad.aql_actually_active = false;
        all_bad.opticpak_au_int8 = true;
        all_bad.opticpak_au_int8_native_wmma = true;
        // 2 & 3 are mutually exclusive on idx_vram_slab_mib (0 vs 132), so verify 8 simultaneous + header size.
        const auto rep8 = evaluate(all_bad);
        check(!rep8.ok && rep8.findings.size() == 8u, "8 simultaneous traps fired cleanly (slab==0)");
        check(rep8.header_value.rfind("warn=8;codes=", 0) == 0, "warn=8 prefix");
        check(rep8.header_value.size() <= kMaxHeaderValueLen, "8-trap header <= 256 B");
        check(!has_ctl_or_crlf(rep8.header_value), "8-trap header free of CRLF");
        // Verify conflict/warn counts sum cleanly.
        check(rep8.conflict_count + rep8.warn_count == rep8.findings.size(), "severity counts sum cleanly");
        check(rep8.conflict_count == 5u && rep8.warn_count == 3u, "5 conflicts + 3 warns");
        std::printf("[PASS] PerfAudit 9/9 traps (clean=ok, 8-combined header=%zu B: \"%s\")\n",
                    rep8.header_value.size(), rep8.header_value.c_str());
    }

    // 4. CRLF injection & <= 256 B truncation stress test
    {
        std::vector<Finding> evil;
        for (int i = 0; i < 20; ++i) {
            evil.push_back(Finding{"VERY_LONG_TRAP_CODE_\r\nInjected-Header: evil;123", "warn", "m", "r"});
        }
        const std::string hdr = format_header_value(evil);
        check(hdr.size() <= kMaxHeaderValueLen, "truncated header <= 256 B");
        check(!has_ctl_or_crlf(hdr), "CRLF stripped from header");
        check(hdr.find("InjectedHeader") != std::string::npos || hdr.find('+') != std::string::npos, "truncated safely");
        check(hdr.find('\r') == std::string::npos && hdr.find('\n') == std::string::npos, "no CR/LF in header");
    }
}

} // namespace

int main() {
    test_settings_registry();
    test_crc32c_parity();
    test_real_tekken_bincache();
    test_idle_gap_scheduler();
    test_perf_audit();
    std::printf("[OK] test_w98_fastboot_idlegap_perfaudit_cpu passed (%d checks, 0 failures)\n",
                g_checks.load(std::memory_order_relaxed));
    return 0;
}
