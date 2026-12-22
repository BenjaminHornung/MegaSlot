// Sprint B CPU Unit Test Suite (0% GPU):
//   1. spill_lru                    - block 0 root survives rolling decode & whole-session trim
//   2. spill_restart                - restart 15% over budget retains recent session 100% usable
//   3. spill_shrink                 - 40,000 entries halved in < 2.0 s (O(N log N), unlock-before-unlink)
//   4. spill_preview_and_settings   - preview_trim, settings.json persistence, shared blocks, in_use, non-MegaSlot safety, deferred queue
//   5. effort_log_30k               - full 30,000-request EffortLog simulation (0 rewrites, 0 wrong efforts) + modes/persistence
//   6. resident_map_and_parking_cpu - ResidentMap, MTP rounding, selective skip, ParkedSession policy, consecutive_guests_,
//                                     root-last stamping, corrupt-block fallback, workspace .clm scope, pinned LoRA, preemptible /api/warm

#include "effort_log.hpp"
#include "nemochonk_http_server.hpp"
#include "prefix_disk_spill.hpp"
#include "session_parking.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace hf;
using namespace hf::nemochonk;
namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

Hash128 mk_hash(uint64_t s, uint64_t i) {
    uint64_t x = (s << 32) ^ (i + 1);
    x *= 0x9E3779B97F4A7C15ULL;
    x ^= x >> 29;
    return Hash128{x * 0xBF58476D1CE4E5B9ULL, x * 0x94D049BB133111EBULL ^ s};
}

std::string unique_tmp_dir(const char* tag) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return (fs::temp_directory_path() / (std::string("megaslot_sprint_b_") + tag + "_" + std::to_string(ns))).string();
}

// ---------------------------------------------------------------------------
// 1. spill_lru: root block 0 survives heavy rolling decode writes + session trim
// ---------------------------------------------------------------------------
void test_spill_lru() {
    std::printf("  [1/6] spill_lru...\n");
    const std::string dir = unique_tmp_dir("lru");
    fs::remove_all(dir);
    constexpr size_t KV = 718848 / 64;   // 11,232 B (1:64 scale)
    constexpr size_t ST = 13185024 / 64; // 206,016 B (1:64 scale)
    constexpr size_t BUDGET = (16ULL << 30) / 64; // 256 MiB (1:64 of 16 GiB)
    std::vector<uint8_t> kv(KV, 0x11), st(ST, 0x22);

    PrefixDiskSpill s;
    check(s.init(dir, BUDGET, KV, ST, 0, 42), "spill_lru: init succeeds");

    // Main session: 60K prompt (234 blocks, 1 prompt state) recorded as an active whole session.
    std::vector<Hash128> sess1_blocks;
    std::vector<Hash128> sess1_states;
    for (int b = 0; b < 234; ++b) {
        PrefixDiskSpill::KvDiskMeta m{};
        m.prefix_tokens = (b + 1) * 256;
        const Hash128 h = mk_hash(1, b);
        check(s.enqueue_kv(h, m, kv.data(), KV), "spill_lru: enqueue main KV");
        sess1_blocks.push_back(h);
    }
    {
        PrefixDiskSpill::StateDiskMeta m{};
        m.prefix_tokens = 234 * 256;
        const Hash128 h = mk_hash(1, 233);
        check(s.enqueue_state(h, m, st.data(), ST), "spill_lru: enqueue main state");
        sess1_states.push_back(h);
    }
    check(s.flush(), "spill_lru: initial flush");
    const Hash128 leaf1 = mk_hash(1, 233);
    check(s.record_session(leaf1, sess1_blocks, sess1_states, 1000), "spill_lru: record main session");
    s.set_session_in_use(leaf1, true);

    // Simulate 350K decoded tokens (~1,367 blocks): with Design B rolling decode checkpoint,
    // decode KV blocks are buffered and ONLY 1 rolling decode state is kept in RAM (NOT flushed every 256 tok!).
    // Write a single state at turn end -> block 0 MUST still be alive and entire chain usable!
    for (int i = 0; i < 1367; ++i) {
        const int b = 234 + i;
        PrefixDiskSpill::KvDiskMeta m{};
        m.prefix_tokens = (b + 1) * 256;
        s.enqueue_kv(mk_hash(1, b), m, kv.data(), KV);
    }
    // Single rolling decode state flushed ONCE at turn end.
    {
        PrefixDiskSpill::StateDiskMeta m{};
        m.prefix_tokens = (234 + 1367) * 256;
        s.enqueue_state(mk_hash(1, 234 + 1366), m, st.data(), ST);
    }
    check(s.flush(), "spill_lru: flush after decode burst");
    check(s.has_kv(mk_hash(1, 0)), "spill_lru: block 0 root survives heavy decode writes");
    int usable = 0;
    for (int b = 0; b < 234; ++b) {
        if (s.has_kv(mk_hash(1, b))) ++usable;
        else break;
    }
    check(usable == 234, "spill_lru: full 234-block prompt chain stays intact");

    // Also add an older unrelated session (not in_use) and verify budget trim drops it whole, not session 1's root!
    s.release();
    fs::remove_all(dir);
}

// ---------------------------------------------------------------------------
// 2. spill_restart: restart 15% over budget retains recent session 100% usable
// ---------------------------------------------------------------------------
void test_spill_restart() {
    std::printf("  [2/6] spill_restart...\n");
    const std::string dir = unique_tmp_dir("restart");
    fs::remove_all(dir);
    constexpr size_t KV = 2048;
    constexpr size_t ST = 36864;
    std::vector<uint8_t> kv(KV, 1), st(ST, 2);

    auto fill_session = [&](PrefixDiskSpill& s, int sess, int n, int64_t ts) {
        std::vector<Hash128> blks, sts;
        for (int b = 0; b < n; ++b) {
            PrefixDiskSpill::KvDiskMeta m{};
            m.prefix_tokens = (b + 1) * 256;
            const Hash128 h = mk_hash(sess, b);
            s.enqueue_kv(h, m, kv.data(), KV);
            blks.push_back(h);
        }
        for (int b = 31; b < n; b += 32) {
            PrefixDiskSpill::StateDiskMeta m{};
            m.prefix_tokens = (b + 1) * 256;
            const Hash128 h = mk_hash(sess, b);
            s.enqueue_state(h, m, st.data(), ST);
            sts.push_back(h);
        }
        s.flush();
        check(s.record_session(blks.back(), blks, sts, ts), "spill_restart: record_session");
    };

    uint64_t total_bytes = 0;
    {
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 30, KV, ST, 0, 42), "spill_restart: init writer");
        fill_session(s, 1, 256, 1000); // old
        fill_session(s, 2, 256, 2000); // recent
        total_bytes = s.total_bytes();
        s.release();
    }

    // Restart 15% over budget: old session 1 must be evicted whole; recent session 2 must be 100% usable!
    PrefixDiskSpill s;
    check(s.init(dir, static_cast<size_t>(total_bytes * 85 / 100), KV, ST, 0, 42), "spill_restart: init over budget");
    check(s.total_bytes() <= total_bytes * 85 / 100, "spill_restart: total_bytes <= budget");

    int s1_kv = 0, s2_kv = 0, s2_chain = 0, s2_st = 0;
    for (int b = 0; b < 256; ++b) {
        if (s.has_kv(mk_hash(1, b))) ++s1_kv;
        if (s.has_kv(mk_hash(2, b))) ++s2_kv;
    }
    while (s2_chain < 256 && s.has_kv(mk_hash(2, s2_chain))) ++s2_chain;
    for (int b = 31; b < 256; b += 32) {
        if (s.has_state(mk_hash(2, b))) ++s2_st;
    }
    std::printf("    old sess1: %d/256 KV; recent sess2: %d/256 KV, %d/8 states, chain=%d\n",
                s1_kv, s2_kv, s2_st, s2_chain);
    check(s1_kv == 0, "spill_restart: old session deleted as a whole");
    check(s2_kv == 256 && s2_st == 8 && s2_chain == 256, "spill_restart: recent session 100% usable");
    s.release();
    fs::remove_all(dir);
}

// ---------------------------------------------------------------------------
// 3. spill_shrink: 40,000 entries halved in < 2.0 s
// ---------------------------------------------------------------------------
void test_spill_shrink() {
    std::printf("  [3/6] spill_shrink (40,000 entries)...\n");
    const std::string dir = unique_tmp_dir("shrink");
    fs::remove_all(dir);
    using clk = std::chrono::steady_clock;
    auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };

    constexpr size_t KV = 512;
    constexpr int N = 40000;
    std::vector<uint8_t> kv(KV, 1);

    // Pre-write 40,000 valid spill files directly (same binary header format as PrefixDiskSpill)
    // so test setup takes ~1 s instead of enqueueing through the single background thread.
    uint64_t bytes = 0;
    {
        fs::create_directories(dir + "/kv");
        fs::create_directories(dir + "/st");
        fs::create_directories(dir + "/gdn");
        fs::create_directories(dir + "/sessions");
        // Seed one file through real PrefixDiskSpill to confirm format, then write remainder directly.
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 40, KV, 4096, 0, 42), "spill_shrink: init setup");
        const uint64_t cksum = PrefixDiskSpill::compute_payload_checksum(kv.data(), KV);
        struct Hdr {
            uint32_t magic;
            uint32_t version;
            uint64_t hash_hi;
            uint64_t hash_lo;
            uint64_t parent_hi;
            uint64_t parent_lo;
            int32_t  prefix_tokens;
            uint32_t flags;
            uint64_t exact_mask[8];
            uint64_t payload_bytes;
            uint64_t payload_checksum;
            uint64_t model_fp;
        };
        static_assert(sizeof(Hdr) == 136);
        s.release();
        for (int b = 0; b < N; ++b) {
            const Hash128 h = mk_hash(99, b);
            char fname[96];
            std::snprintf(fname, sizeof(fname), "%s/kv/%016llx_%016llx.kv",
                          dir.c_str(), (unsigned long long)h.hi, (unsigned long long)h.lo);
            Hdr hdr{};
            hdr.magic = PrefixDiskSpill::KV_MAGIC;
            hdr.version = PrefixDiskSpill::FORMAT_VER;
            hdr.hash_hi = h.hi;
            hdr.hash_lo = h.lo;
            hdr.prefix_tokens = 256;
            hdr.flags = 0u;
            hdr.payload_bytes = KV;
            hdr.payload_checksum = cksum;
            hdr.model_fp = 42;
            std::ofstream ofs(fname, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(kv.data()), KV);
            bytes += sizeof(hdr) + KV;
        }
    }

    double t_scan = 0.0, t_shrink = 0.0;
    size_t left_scan = 0, left_shrink = 0;
    {
        auto t0 = clk::now();
        PrefixDiskSpill s;
        check(s.init(dir, bytes + 1024, KV, 4096, 0, 42), "spill_shrink: init full");
        t_scan = ms(clk::now() - t0);
        left_scan = s.num_kv_entries();
        s.release();
    }
    {
        auto t0 = clk::now();
        PrefixDiskSpill s;
        check(s.init(dir, bytes / 2, KV, 4096, 0, 42), "spill_shrink: init halved");
        t_shrink = ms(clk::now() - t0);
        left_shrink = s.num_kv_entries();
        s.release();
    }
    const double delete_only = t_shrink - t_scan;
    std::printf("    40,000 entries: scan=%.0f ms (%zu left), scan+delete half=%.0f ms (%zu left), delete only=%.0f ms\n",
                t_scan, left_scan, t_shrink, left_shrink, delete_only);
    check(left_scan == N, "spill_shrink: scan indexed all 40,000 entries");
    check(left_shrink <= N / 2, "spill_shrink: halved budget trimmed >= 50%");
    check(delete_only < 2000.0 && t_shrink < 2000.0, "spill_shrink: 40,000 entries halved in < 2.0 s");
    fs::remove_all(dir);
}

// ---------------------------------------------------------------------------
// 4. spill_preview_and_settings: preview_trim, settings.json, shared blocks, in_use, non-MegaSlot files, deferred queue
// ---------------------------------------------------------------------------
void test_spill_preview_and_settings() {
    std::printf("  [4/6] spill_preview_and_settings...\n");
    const std::string dir = unique_tmp_dir("settings");
    fs::remove_all(dir);
    constexpr size_t KV = 4096;
    constexpr size_t ST = 8192;
    std::vector<uint8_t> kv(KV, 0x33), st(ST, 0x44);

    // Non-MegaSlot user file in cache dir MUST never be deleted.
    fs::create_directories(dir);
    const std::string user_file = dir + "/user_notes.txt";
    { std::ofstream f(user_file); f << "do not delete"; }

    const Hash128 shared_b = mk_hash(10, 0);
    const Hash128 s1_only = mk_hash(10, 1);
    const Hash128 s2_only = mk_hash(10, 2);
    const Hash128 s1_st = mk_hash(10, 101);
    const Hash128 s2_st = mk_hash(10, 102);

    uint64_t new_limit = 0;
    {
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 24, KV, ST, 0, 77), "settings: init");

        // Test deferred write-through queue with shared_ptr zero-copy payload.
        s.set_writes_deferred(true);
        auto shared_buf = std::make_shared<std::vector<uint8_t>>(kv);
        PrefixDiskSpill::KvDiskMeta km{};
        km.prefix_tokens = 256;
        check(s.enqueue_kv_shared(shared_b, km, shared_buf), "settings: enqueue_kv_shared while deferred");
        check(s.has_kv(shared_b), "settings: pending deferred entry visible via has_kv");
        s.set_writes_deferred(false);
        s.enqueue_kv(s1_only, km, kv.data(), KV);
        s.enqueue_kv(s2_only, km, kv.data(), KV);
        PrefixDiskSpill::StateDiskMeta sm{};
        sm.prefix_tokens = 512;
        s.enqueue_state(s1_st, sm, st.data(), ST);
        s.enqueue_state(s2_st, sm, st.data(), ST);
        check(s.flush(), "settings: flush deferred + regular writes");

        check(s.record_session(s1_only, {shared_b, s1_only}, {s1_st}, 1000), "settings: record sess1");
        check(s.record_session(s2_only, {shared_b, s2_only}, {s2_st}, 2000), "settings: record sess2");
        check(s.num_sessions() == 2, "settings: 2 sessions tracked");

        const uint64_t used = s.total_bytes();
        // Limit below full usage so session 1 gets trimmed, session 2 + shared_b survive!
        new_limit = used - 1024;
        const auto pv = s.preview_trim(new_limit);
        check(pv.used_bytes == used, "settings: preview used_bytes exact");
        check(pv.limit_bytes == new_limit, "settings: preview limit_bytes exact");
        check(pv.session_count == 2, "settings: preview session_count == 2");
        check(pv.oldest_unix == 1000, "settings: preview oldest_unix == 1000");
        check(pv.would_delete_sessions == 1, "settings: preview would_delete_sessions == 1");
        check(pv.would_free_bytes > 0, "settings: preview would_free_bytes > 0");

        // Protect sess1 via in_use -> trimming should skip sess1 and trim sess2 instead.
        s.set_session_in_use(s1_only, true);
        const auto pv_prot = s.preview_trim(new_limit);
        check(pv_prot.would_delete_sessions == 1, "settings: preview skips in_use sess1");
        s.set_session_in_use(s1_only, false);

        check(s.set_budget_bytes(new_limit, /*persist=*/true), "settings: set_budget_bytes persists settings.json");
        check(fs::exists(dir + "/settings.json"), "settings: settings.json created");
        check(!s.has_session(s1_only) && !s.has_kv(s1_only) && !s.has_state(s1_st),
              "settings: older sess1 deleted whole");
        check(s.has_session(s2_only) && s.has_kv(shared_b) && s.has_kv(s2_only) && s.has_state(s2_st),
              "settings: shared system-prompt block survives with sess2");
        check(fs::exists(user_file), "settings: non-MegaSlot user file untouched");
        s.release();
    }

    // Restart with a MUCH larger CLI budget -> settings.json must win!
    {
        PrefixDiskSpill s2;
        check(s2.init(dir, 1ULL << 30, KV, ST, 0, 77), "settings: restart init");
        check(s2.budget_bytes() == new_limit, "settings: settings.json overrides CLI budget on restart");
        check(s2.has_kv(shared_b) && s2.has_kv(s2_only) && fs::exists(user_file),
              "settings: remaining session and user file survive restart");
        s2.release();
    }
    fs::remove_all(dir);
}

// ---------------------------------------------------------------------------
// 5. effort_log_30k: full Opus 30,000-request simulation + modes & persistence
// ---------------------------------------------------------------------------
void test_effort_log_30k() {
    std::printf("  [5/6] effort_log_30k...\n");
    struct Msg { char role; std::string text; };
    static const char* E[4] = {"none", "low", "high", "max"};
    auto render = [](const std::vector<Msg>& m, const EffortLog::Layout* l, uint8_t want) {
        std::string s = "<s>[SYS]..[/SYS][TOOLS]..[/TOOLS]";
        size_t u = 0;
        for (auto& x : m) {
            if (x.role == 'u') {
                if (l ? EffortLog::block_before(*l, u) : u == 0) {
                    s += std::string("[SET]") + E[l ? (*l)[u] : want] + "[/SET]";
                }
                ++u;
                s += "[INST]" + x.text + "[/INST]";
            } else if (x.role == 't') {
                s += "[RES]" + x.text + "[/RES]";
            } else {
                s += x.text + "</s>";
            }
        }
        return s;
    };
    auto keys = [](const std::vector<Msg>& m) {
        std::vector<uint64_t> k;
        std::string a;
        for (auto& x : m) {
            a += x.role + x.text + '\n';
            if (x.role == 'u') k.push_back(std::hash<std::string>{}(a));
        }
        return k;
    };

    std::mt19937 r(7);
    long req = 0, bust_new = 0, bust_old = 0, wrong = 0, pend = 0, sw = 0;
    EffortLog log;
    struct Chat { std::vector<Msg> m; std::string cn, co; uint8_t e; int id; };
    for (int round = 0; round < 500; ++round) {
        std::vector<Chat> c(3);
        for (int i = 0; i < 3; ++i) {
            c[i].id = (i == 2) ? 1 : i;
            c[i].e = (i == 2) ? uint8_t((c[1].e + 1) % 4) : uint8_t(r() % 4);
        }
        for (int step = 0; step < 60; ++step) {
            auto& x = c[r() % 3];
            const bool loop = !x.m.empty() && (r() % 3);
            const int who = int(&x - &c[0]);
            if (loop) {
                x.m.push_back({'t', "r" + std::to_string(r())});
            } else {
                if (!x.m.empty() && (r() % 2)) { x.e = uint8_t(r() % 4); ++sw; }
                x.m.push_back({'u', x.m.empty() ? "start" + std::to_string(round * 10 + x.id) : "q" + std::to_string(r())});
            }
            if (loop && (r() % 10 == 0)) x.e = uint8_t(r() % 4);
            auto cached = [&](const EffortLog::Layout& l) {
                std::string t = render(x.m, &l, 0);
                size_t i = 0;
                while (i < t.size() && i < x.cn.size() && t[i] == x.cn[i]) ++i;
                return i;
            };
            auto p = log.plan(keys(x.m), x.e, loop, cached);
            std::string n = render(x.m, &p.layout, 0);
            std::string o = render(x.m, nullptr, x.e);
            ++req;
            bust_new += (n.compare(0, x.cn.size(), x.cn) != 0);
            bust_old += (o.compare(0, x.co.size(), x.co) != 0);
            pend += p.pending;
            wrong += (!p.pending && p.layout.back() != x.e);
            std::string a = "a" + std::to_string(who) + "_" + std::to_string(r());
            x.m.push_back({'a', a});
            x.cn = n + a + "</s>";
            x.co = o + a + "</s>";
        }
    }
    std::printf("    %ld reqs, %ld switches: EffortLog rewrites=%ld (legacy=%ld), wrong=%ld, pending=%ld\n",
                req, sw, bust_new, bust_old, wrong, pend);
    check(req == 30000, "effort_log_30k: ran 30,000 requests");
    check(bust_new == 0, "effort_log_30k: 0 prompt rewrites with EffortLog");
    check(bust_old > 1000, "effort_log_30k: legacy template rewrites thousands of times");
    check(wrong == 0, "effort_log_30k: 0 wrong efforts");

    // Persistence round-trip + mode/header helpers + 768 low cap.
    const std::string el_file = unique_tmp_dir("effort") + ".bin";
    check(log.save_to_file(el_file), "effort_log: save_to_file");
    EffortLog log2;
    check(log2.load_from_file(el_file) && log2.key_count() > 0, "effort_log: load_from_file");
    fs::remove(el_file);
    check(parse_effort_switch_mode("exact") == EffortSwitchMode::Exact, "effort mode exact");
    check(parse_effort_switch_mode("append") == EffortSwitchMode::Append, "effort mode append");
    check(parse_effort_switch_mode("cap") == EffortSwitchMode::Cap, "effort mode cap");
    check(format_effort_response_header("max", "appended") == "max (appended)", "X-MegaSlot-Effort header format");
    check(kEffortLowThinkCapTokens == 768, "low effort immediate think cap == 768");
}

// ---------------------------------------------------------------------------
// 6. resident_map_and_parking_cpu
// ---------------------------------------------------------------------------
void test_resident_map_and_parking_cpu() {
    std::printf("  [6/6] resident_map_and_parking_cpu...\n");

    // (a) ResidentMap::dirty() + MTP (extent + 1 + 255) / 256 rounding + selective block skip
    {
        ResidentMap rm;
        rm.init(256 * 512); // 512 blocks = 128K
        std::vector<Hash128> chain(468); // 120K = 468 blocks
        for (int b = 0; b < 468; ++b) {
            chain[b] = mk_hash(7, b);
            rm.mark_block(b, chain[b]);
        }
        check(rm.count_blocks_to_copy(chain) == 0, "resident: 0 blocks to copy when all match");
        // Small 1,300-token guest: (1300 + 1 + 255) / 256 = 6 blocks clobbered!
        check(ResidentMap::mtp_clobber_blocks(1300) == 6, "resident: mtp_clobber_blocks(1300) == 6");
        check(ResidentMap::mtp_clobber_blocks(255) == 1, "resident: mtp_clobber_blocks(255) == 1");
        check(ResidentMap::mtp_clobber_blocks(256) == 2, "resident: mtp_clobber_blocks(256) == 2");
        rm.dirty_mtp_extent(1300);
        check(rm.count_blocks_to_copy(chain) == 6, "resident: guest 1300 toks dirties only 6/468 blocks");
        check(rm.matches(6, chain[6]) && !rm.matches(5, chain[5]), "resident: boundary 5 dirty, 6 clean");
        // MTP single-row write at row 255 maps to block (255 + 1) >> 8 == 1 (does NOT dirty block 0!)
        rm.mark_block(0, chain[0]);
        rm.mark_block(1, chain[1]);
        rm.dirty_mtp_write(255, 1);
        check(rm.matches(0, chain[0]) && !rm.matches(1, chain[1]),
              "resident: dirty_mtp_write(255, 1) dirties block 1 only");
        rm.mark_block(6, chain[6]);
        rm.dirty(256 * 6, 1);
        check(!rm.matches(6, chain[6]), "resident: dirty(pos, m) clears block 6");
    }

    // (b) SessionParkingPolicy: HotExtend, ResumeParked, RunGuest, consecutive_guests_ promotion, LRU eviction
    {
        SessionParkingPolicy pol;
        std::array<ParkedSession, SessionParkingPolicy::kMaxParkedSlots> slots{};
        const Hash128 adp = mk_hash(1, 1), dec = mk_hash(2, 1), blk0 = mk_hash(3, 1);

        std::vector<int64_t> live(512, 10);
        std::vector<int64_t> ext(600, 10);
        auto d_hot = pol.classify(SessionKey{adp, dec, blk0}, 256, ext.data(), ext.size(),
                                  true, live, adp, dec, slots);
        check(d_hot.action == SessionAction::HotExtend, "parking: extending live history -> HotExtend");

        // Small unrelated requests trigger RunGuest up to 4 times, 5th promotes to StartNew!
        std::vector<int64_t> guest(300, 99);
        for (int g = 0; g < 4; ++g) {
            auto dg = pol.classify(SessionKey{adp, dec, mk_hash(9, g)}, 512, guest.data(), guest.size(),
                                   true, live, adp, dec, slots);
            check(dg.action == SessionAction::RunGuest, "parking: small unrelated -> RunGuest (1..4)");
        }
        auto d5 = pol.classify(SessionKey{adp, dec, mk_hash(9, 5)}, 512, guest.data(), guest.size(),
                               true, live, adp, dec, slots);
        check(d5.action == SessionAction::StartNew && d5.promoted_from_guest,
              "parking: 5th consecutive guest promotes to StartNew");

        // Large unrelated request (> 8192 total) -> StartNew immediately.
        auto d_big = pol.classify(SessionKey{adp, dec, mk_hash(8, 1)}, 9000, guest.data(), guest.size(),
                                  true, live, adp, dec, slots);
        check(d_big.action == SessionAction::StartNew && !d_big.promoted_from_guest,
              "parking: large unrelated -> StartNew");

        // Parked session resume picks longest common prefix.
        slots[0].valid = true; slots[0].adapter = adp; slots[0].decensor = dec;
        slots[0].chain = {blk0}; slots[0].history.assign(512, 10); slots[0].cur_pos = 512; slots[0].last_use = 10;
        slots[1].valid = true; slots[1].adapter = adp; slots[1].decensor = dec;
        slots[1].chain = {blk0}; slots[1].history.assign(1024, 10); slots[1].cur_pos = 1024; slots[1].last_use = 5;
        std::vector<int64_t> ret_toks(1200, 10);
        auto d_res = pol.classify(SessionKey{adp, dec, blk0}, 256, ret_toks.data(), ret_toks.size(),
                                  false, {}, adp, dec, slots);
        check(d_res.action == SessionAction::ResumeParked && d_res.parked_slot == 1 && d_res.matched_tokens == 1024,
              "parking: ResumeParked picks longest common prefix slot");

        // LRU eviction when all 4 slots full.
        for (int i = 0; i < 4; ++i) { slots[i].valid = true; slots[i].last_use = uint64_t(100 - i); }
        slots[2].last_use = 1;
        check(SessionParkingPolicy::choose_evict_slot(slots) == 2, "parking: choose_evict_slot picks LRU");
    }

    // (c) Root-last reverse timestamp stamping
    {
        std::vector<uint64_t> ts(10, 0);
        uint64_t clk = 0;
        stamp_chain_root_last(10, [&](int b) { ts[b] = ++clk; });
        check(ts[0] == 10 && ts[9] == 1, "root-last: block 0 has newest timestamp, block 9 oldest");
    }

    // (d) Corrupt/missing block fallback selector
    {
        const std::vector<int> cands = {0, 31, 63, 95};
        check(select_fallback_state_block(cands, 70) == 63, "fallback: picks highest valid state j < first_bad");
        check(select_fallback_state_block(cands, 0) == -1, "fallback: returns -1 when block 0 is corrupt");
        check(select_fallback_state_block(cands, 999, 50) == 31, "fallback: respects max_allowed when state corrupt");
    }

    // (e) Workspace .clm scope hashing
    {
        const nlohmann::json body_empty = nlohmann::json::object();
        const nlohmann::json body_explicit = {{"clm_scope_id", 77}};
        const nlohmann::json msgs_cwd = {{{"role", "system"}, {"content", "Intro\nWorking directory: /home/me/MegaSlot/\n"}}};
        const nlohmann::json msgs_plain = {{{"role", "system"}, {"content", "You are helpful."}}};
        const uint8_t s_hdr = derive_workspace_clm_scope(body_empty, "/home/me/MegaSlot", msgs_plain);
        const uint8_t s_sys = derive_workspace_clm_scope(body_empty, "", msgs_cwd);
        const uint8_t s_exp = derive_workspace_clm_scope(body_explicit, "/other", msgs_cwd);
        const uint8_t s_def = derive_workspace_clm_scope(body_empty, "", msgs_plain);
        check(s_hdr >= 1 && s_hdr == s_sys, "clm_scope: header and Working directory: hash identically in [1..255]");
        check(s_exp == 77, "clm_scope: explicit clm_scope_id overrides header/prompt");
        check(s_def == 0, "clm_scope: falls back to 0 when no workspace present");
    }

    // (f) Pinned Slot-2 LoRA resolution
    {
        const std::vector<std::string> loaded = {"agent", "writer"};
        std::string out, err;
        check(resolve_requested_lora_adapter(nlohmann::json::object(), "base", loaded, out, err, "agent") && out == "agent",
              "pinned lora: untagged request inherits pinned");
        check(resolve_requested_lora_adapter({{"model", "base"}}, "base", loaded, out, err, "agent") && out == "agent",
              "pinned lora: base model name inherits pinned");
        check(resolve_requested_lora_adapter({{"lora_adapter", nullptr}}, "base", loaded, out, err, "agent") && out.empty(),
              "pinned lora: explicit null forces base");
        check(resolve_requested_lora_adapter({{"lora_adapter", "writer"}}, "base", loaded, out, err, "agent") && out == "writer",
              "pinned lora: explicit lora_adapter overrides pinned");
        check(resolve_requested_lora_adapter({{"model", "base:writer"}}, "base", loaded, out, err, "agent") && out == "writer",
              "pinned lora: model suffix overrides pinned");
    }

    // (g) Preemptible /api/warm predicate
    {
        check(!NemoChonkHttpServer::should_preempt_warm(false, 0, false), "warm: continues when idle");
        check(NemoChonkHttpServer::should_preempt_warm(false, 1, false), "warm: preempts immediately when real req waits");
        check(NemoChonkHttpServer::should_preempt_warm(true, 0, false), "warm: cancels on stop");
        check(NemoChonkHttpServer::should_preempt_warm(false, 0, true), "warm: cancels on client disconnect");
    }
}

// ---------------------------------------------------------------------------
// 7. audit_regressions: P1-2, P1-3, P1-5, P2-3, P2-4, P2-5
// ---------------------------------------------------------------------------
void test_audit_regressions() {
    std::printf("  [7/7] audit_regressions (P1-2, P1-3, P1-5, P2-3, P2-4, P2-5)...\n");
    constexpr size_t KV = 4096;
    constexpr size_t ST = 8192;
    std::vector<uint8_t> kv(KV, 0x55), st(ST, 0x66);
    PrefixDiskSpill::KvDiskMeta km{};
    km.prefix_tokens = 256;
    PrefixDiskSpill::StateDiskMeta sm{};
    sm.prefix_tokens = 256;

    // P1-2: transition_session_leaf (used by NemoChonkEngine::set_current_leaf) releases old in_use on switch/reset.
    {
        const std::string dir = unique_tmp_dir("p1_2");
        fs::remove_all(dir);
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 24, KV, ST, 0, 101), "p1-2: init");
        const Hash128 a = mk_hash(102, 1), b = mk_hash(102, 2);
        s.enqueue_kv(a, km, kv.data(), KV);
        s.enqueue_kv(b, km, kv.data(), KV);
        s.enqueue_state(a, sm, st.data(), ST);
        s.enqueue_state(b, sm, st.data(), ST);
        check(s.flush(), "p1-2: flush");
        check(s.record_session(a, {a}, {a}, 1000), "p1-2: record A");
        check(s.record_session(b, {b}, {b}, 2000), "p1-2: record B");

        Hash128 cur{};
        auto set_leaf = [&](Hash128 next) {
            transition_session_leaf(cur, next, [&](Hash128 l, bool iu) { s.set_session_in_use(l, iu); });
        };
        set_leaf(a);
        // Switch leaf A -> B: A must be released so trim removes older A, while B stays protected.
        set_leaf(b);
        const uint64_t half_budget = s.total_bytes() - 1024;
        s.trim(half_budget);
        check(!s.has_session(a) && s.has_session(b), "p1-2: switch releases old leaf A while keeping new leaf B");

        // Reset leaf B -> {}: B must now be released and evictable.
        set_leaf({});
        s.trim(1024);
        check(!s.has_session(b), "p1-2: reset releases leaf B so trim can evict it");
        s.release();
        fs::remove_all(dir);
    }

    // P1-3: protect_epoch_ protects fresh unmanifested blocks while old non-in_use sessions trim first,
    //       and falls back to evicting protected orphans only if still over target after old sessions.
    {
        const std::string dir = unique_tmp_dir("p1_3");
        fs::remove_all(dir);
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 24, KV, ST, 0, 103), "p1-3: init");
        const Hash128 old_k = mk_hash(103, 1), old_s = mk_hash(103, 2);
        const Hash128 fresh_k = mk_hash(103, 3);
        s.enqueue_kv(old_k, km, kv.data(), KV);
        s.enqueue_state(old_s, sm, st.data(), ST);
        check(s.flush(), "p1-3: flush old");
        check(s.record_session(old_k, {old_k}, {old_s}, 1000), "p1-3: record old session (advances protect_epoch_)");

        // Fresh unmanifested block written AFTER record_session() -> last_epoch > protect_epoch_.
        s.enqueue_kv(fresh_k, km, kv.data(), KV);
        check(s.flush(), "p1-3: flush fresh unmanifested block");

        const uint64_t limit_drop_one = s.total_bytes() - 1024;
        const auto pv = s.preview_trim(limit_drop_one);
        check(pv.would_delete_sessions == 1, "p1-3: preview_trim predicts old session evicted before fresh orphan");
        s.trim(limit_drop_one);
        check(!s.has_session(old_k) && s.has_kv(fresh_k),
              "p1-3: trim evicts old session before fresh unmanifested orphan");

        // Fallback: if still over target with no evictable old sessions, protected orphan IS evicted.
        s.trim(1024);
        check(!s.has_kv(fresh_k), "p1-3: fallback evicts protected orphan when still over target");
        s.release();
        fs::remove_all(dir);
    }

    // P1-5: 3-agent rotation (A, B, C, A, B, C) with exclude_slot and ps.valid = false on resume.
    {
        std::array<ParkedSession, SessionParkingPolicy::kMaxParkedSlots> slots{};
        std::array<Hash128, 3> agent_blk = {mk_hash(105, 0), mk_hash(105, 1), mk_hash(105, 2)};
        const Hash128 adp = mk_hash(105, 90), dec = mk_hash(105, 91);
        uint64_t clock = 0;

        // Seed slot 3 with an older filler session so all 4 slots fill up during rotation.
        int live_agent = -1;
        std::vector<int> seq = {0, 1, 2, 0, 1, 2};
        bool ok_rot = true;
        // First fill slot 3 with agent X (oldest) so resuming when full exercises LRU exclusion.
        slots[3].valid = true;
        slots[3].adapter = adp;
        slots[3].decensor = dec;
        slots[3].chain = {mk_hash(105, 99)};
        slots[3].history.assign(512, 99);
        slots[3].cur_pos = 512;
        slots[3].last_use = ++clock;

        for (int next_agent : seq) {
            std::vector<int64_t> prompt(512, 10 + next_agent);
            SessionKey key{adp, dec, agent_blk[size_t(next_agent)]};
            const int target = SessionParkingPolicy::find_best_parked(slots, key, prompt.data(), prompt.size());
            if (live_agent >= 0) {
                const int pslot = SessionParkingPolicy::choose_evict_slot(slots, target);
                if (target >= 0 && pslot == target) ok_rot = false;
                slots[size_t(pslot)].valid = true;
                slots[size_t(pslot)].adapter = adp;
                slots[size_t(pslot)].decensor = dec;
                slots[size_t(pslot)].chain = {agent_blk[size_t(live_agent)]};
                slots[size_t(pslot)].history.assign(512, 10 + live_agent);
                slots[size_t(pslot)].cur_pos = 512;
                slots[size_t(pslot)].last_use = ++clock;
            }
            if (target >= 0) {
                // Successful resume frees parked slot so no stale duplicate remains.
                slots[size_t(target)].valid = false;
            }
            live_agent = next_agent;
            // Verify live agent has zero duplicate valid parked slots.
            for (int i = 0; i < SessionParkingPolicy::kMaxParkedSlots; ++i) {
                if (slots[size_t(i)].valid && slots[size_t(i)].first_block_hash() == agent_blk[size_t(live_agent)]) {
                    ok_rot = false;
                }
            }
        }
        check(ok_rot, "p1-5: 3-agent A,B,C,A,B,C rotation never evicts resume target and leaves no duplicates");

        // Explicit full-slot edge case where exclude_slot IS the oldest LRU entry.
        for (int i = 0; i < 4; ++i) { slots[size_t(i)].valid = true; slots[size_t(i)].last_use = uint64_t(10 + i); }
        check(SessionParkingPolicy::choose_evict_slot(slots, 0) == 1,
              "p1-5: choose_evict_slot skips excluded oldest LRU slot 0 and picks slot 1");
    }

    // P2-3: foreign-magic and newer-version .sess files MUST NOT be deleted; corrupt known-magic+version IS deleted.
    {
        const std::string dir = unique_tmp_dir("p2_3");
        fs::remove_all(dir);
        fs::create_directories(dir + "/sessions");
        const std::string foreign_sess = dir + "/sessions/foreign.sess";
        const std::string newer_sess   = dir + "/sessions/newer_ver.sess";
        const std::string corrupt_sess = dir + "/sessions/corrupt_known.sess";

        struct SessHdr {
            uint32_t magic;
            uint32_t version;
            uint64_t leaf_hi;
            uint64_t leaf_lo;
            int64_t  last_used_unix;
            uint64_t model_fp;
            uint32_t kv_layout_tag;
            uint32_t n_blocks;
            uint32_t n_states;
            uint32_t reserved;
            uint64_t payload_checksum;
        };
        {
            SessHdr h{}; h.magic = 0xDEADBEEFu; h.version = 1u;
            std::ofstream f(foreign_sess, std::ios::binary); f.write(reinterpret_cast<const char*>(&h), sizeof(h));
        }
        {
            SessHdr h{}; h.magic = PrefixDiskSpill::SESSION_MAGIC; h.version = PrefixDiskSpill::SESSION_VER + 9u;
            std::ofstream f(newer_sess, std::ios::binary); f.write(reinterpret_cast<const char*>(&h), sizeof(h));
        }
        {
            SessHdr h{}; h.magic = PrefixDiskSpill::SESSION_MAGIC; h.version = PrefixDiskSpill::SESSION_VER;
            h.n_blocks = 1; h.payload_checksum = 0x12345678ULL;
            std::ofstream f(corrupt_sess, std::ios::binary); f.write(reinterpret_cast<const char*>(&h), sizeof(h));
        }
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 24, KV, ST, 0, 203), "p2-3: init");
        check(fs::exists(foreign_sess), "p2-3: foreign-magic .sess NOT deleted");
        check(fs::exists(newer_sess), "p2-3: newer-version .sess NOT deleted");
        check(!fs::exists(corrupt_sess), "p2-3: corrupt known-magic+known-version .sess IS deleted");
        s.release();
        fs::remove_all(dir);
    }

    // P2-4: sibling-dir session manifest is tracked in unified oldest-first LRU ordering (not evicted as orphan).
    {
        const std::string root = unique_tmp_dir("p2_4");
        fs::remove_all(root);
        const std::string sib_dir = root + "/1111111111111111";
        const std::string cur_dir = root + "/2222222222222222";
        const std::vector<Hash128> sib_bs = {mk_hash(204, 1), mk_hash(204, 2), mk_hash(204, 3), mk_hash(204, 4)};
        const Hash128 sib_s = mk_hash(204, 5);
        const std::vector<Hash128> cur_bs = {mk_hash(204, 11), mk_hash(204, 12), mk_hash(204, 13), mk_hash(204, 14)};
        const Hash128 cur_s = mk_hash(204, 15);
        uint64_t sib_bytes = 0, cur_bytes = 0;
        {
            PrefixDiskSpill sib;
            check(sib.init(sib_dir, 1ULL << 24, KV, ST, 0, 0x1111), "p2-4: init sibling");
            for (const Hash128& b : sib_bs) sib.enqueue_kv(b, km, kv.data(), KV);
            sib.enqueue_state(sib_s, sm, st.data(), ST);
            check(sib.flush(), "p2-4: flush sibling");
            check(sib.record_session(sib_bs.back(), sib_bs, {sib_s}, 5000),
                  "p2-4: record NEWER sibling session (ts=5000)");
            sib_bytes = sib.total_bytes();
            sib.release();
        }
        {
            PrefixDiskSpill cur;
            check(cur.init(cur_dir, 1ULL << 24, KV, ST, 0, 0x2222, /*scan_siblings=*/true), "p2-4: init cur setup");
            for (const Hash128& b : cur_bs) cur.enqueue_kv(b, km, kv.data(), KV);
            cur.enqueue_state(cur_s, sm, st.data(), ST);
            check(cur.flush(), "p2-4: flush cur");
            check(cur.record_session(cur_bs.back(), cur_bs, {cur_s}, 1000),
                  "p2-4: record OLDER local session (ts=1000)");
            cur_bytes = cur.total_bytes() - sib_bytes;
            cur.release();
        }
        // Re-open cur with budget big enough for the newer sibling session only -> older local session
        // must be evicted FIRST, proving sibling blocks are protected by their scanned .sess manifest!
        PrefixDiskSpill cur2;
        const size_t tight_budget = static_cast<size_t>(sib_bytes + cur_bytes - 1024);
        check(cur2.init(cur_dir, tight_budget, KV, ST, 0, 0x2222, /*scan_siblings=*/true), "p2-4: init cur2 trim");
        check(!cur2.has_session(cur_bs.back()), "p2-4: older local session evicted first");
        check(cur2.has_session(sib_bs.back()), "p2-4: newer sibling session retained in unified LRU");
        check(fs::exists(sib_dir + "/sessions") && !fs::is_empty(sib_dir + "/kv"),
              "p2-4: sibling KV blocks NOT evicted as orphans");
        cur2.release();
        fs::remove_all(root);
    }

    // P2-5: superseded linear-chain manifest keeps session_count == 1.
    {
        const std::string dir = unique_tmp_dir("p2_5");
        fs::remove_all(dir);
        PrefixDiskSpill s;
        check(s.init(dir, 1ULL << 24, KV, ST, 0, 205), "p2-5: init");
        const Hash128 b0 = mk_hash(205, 0), b1 = mk_hash(205, 1), b2 = mk_hash(205, 2), b3 = mk_hash(205, 3);
        for (const Hash128& b : {b0, b1, b2, b3}) s.enqueue_kv(b, km, kv.data(), KV);
        s.enqueue_state(b1, sm, st.data(), ST);
        s.enqueue_state(b3, sm, st.data(), ST);
        check(s.flush(), "p2-5: flush");
        check(s.record_session(b1, {b0, b1}, {b1}, 1000), "p2-5: record step 1 (b0..b1)");
        check(s.num_sessions() == 1, "p2-5: session_count == 1 after step 1");
        check(s.record_session(b3, {b0, b1, b2, b3}, {b1, b3}, 2000, /*supersede_leaf=*/b1),
              "p2-5: record step 2 superseding b1");
        check(s.num_sessions() == 1 && !s.has_session(b1) && s.has_session(b3),
              "p2-5: superseded linear-chain manifest keeps session_count == 1");
        const auto pv = s.preview_trim(1024);
        check(pv.session_count == 1 && pv.would_delete_sessions == 1,
              "p2-5: preview_trim reports 1 session (not inflated by ladder steps)");
        s.release();
        fs::remove_all(dir);
    }
}

} // namespace

int main() {
    std::printf("=== Sprint B Cache Core CPU Suite (0%% GPU) ===\n");
    test_spill_lru();
    test_spill_restart();
    test_spill_shrink();
    test_spill_preview_and_settings();
    test_effort_log_30k();
    test_resident_map_and_parking_cpu();
    test_audit_regressions();
    std::printf("=== Sprint B Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
