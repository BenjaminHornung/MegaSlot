// Reuse the W118 wire-level fixture without changing its standalone entry point.
#define main w118_lazy_suite_main
#include "test_w118_a_pro7_lazy_truncate_cpu.cpp"
#undef main
#include "nemochonk_w120_pro7_prefix_skip_http.hpp"
#include <numeric>

using hf::Hash128;
using hf::nemochonk::w119b::ResidentPrefix;
namespace http = hf::nemochonk::w120b;

int main() {
    constexpr uint32_t prompt = 432276, verified = 432390, accepted = 432387;
    constexpr uint32_t restored = 432128, block = ResidentPrefix::block;
    MockSidecar side(verified, "w122b");
    ipc::Pro7IpcClient client;
    if (!side.ok() || !client.connect(side.path(), 2000, 4000)) return 1;
    client.set_lazy_truncate(true);
    std::vector<int64_t> history(verified);
    std::iota(history.begin(), history.end(), int64_t{1});
    auto incoming = history;
    incoming.resize(prompt);
    incoming[432248] ^= 1;
    const int common = http::common_prefix_len(history, incoming, accepted);
    CHECK(common == 432248);

    // Deterministic identity fixture. Production supplies BLAKE3.
    auto step = [](Hash128 h, const int64_t* ids, int n) {
        for (int i = 0; i < n; ++i) h.lo = mix64(h.lo ^ uint64_t(ids[i]));
        return h;
    };
    ResidentPrefix old, live, off;
    old.enabled = true;
    live.enabled = true;
    for (auto* p : {&old, &live, &off})
        p->stage(0, 1, {}, std::span(history).first(prompt), true, step);
    std::vector<Hash128> hashes;
    Hash128 h{};
    for (uint32_t i = 0; i < restored; i += block)
        hashes.push_back(h = step(h, incoming.data() + i, block));

    constexpr uint32_t chunk = 8192;
    std::vector<uint8_t> kv(chunk * kK4V2RowBytes, 3), idx(chunk * kIdxI4RowBytes, 4);
    auto append = [&](uint32_t start, uint32_t end) {
        for (uint32_t l = 0; l < kL; ++l)
            for (uint32_t i = start; i < end; i += chunk)
                if (!client.append_kv_rows(l, i, std::min(chunk, end - i), kv.data(), idx.data()))
                    return false;
        return true;
    };
    if (!append(0, prompt) || !append(prompt, verified)) return 1;
    std::array<uint32_t, kL> synced;
    synced.fill(verified);
    const auto resets = side.reset_rpcs();
    CHECK(client.truncate_sequence_lazy(accepted));
    CHECK(side.reset_rpcs() == resets);
    old.invalidate(); // pre-fix reject
    live.clamp_to(accepted);
    for (auto& n : synced) n = std::min(n, accepted);
    CHECK(client.lazy_dirty_layers() == kL);
    CHECK(!client.solo_prefix_ready(synced));
    CHECK(live.ready_for_restore(client, synced));
    CHECK(client.lazy_dirty_layers() == 0);
    CHECK(side.blk_proj(0, accepted / 64) == kInvalidBlk);
    auto wrong = synced;
    --wrong.back();
    CHECK(!live.ready_for_restore(client, wrong));

    // Compact host mirror, one byte per KV and index row.
    std::vector<uint8_t> mk(restored, 3), mi(restored, 4), disk(2 * block, 3);
    std::fill(disk.begin() + block, disk.end(), 4);
    auto same = [&](size_t b) {
        return hf::nemochonk::w119b::same_block(disk, b, 1, mk.data(), restored, block,
                                                mi.data(), restored, block);
    };
    auto match = [&](ResidentPrefix& p) { return p.match(0, 1, synced, common, hashes, same); };
    old.finish(match(old));
    CHECK(old.hits == 0 && old.fallbacks == 1 && old.saved == 0);
    off.finish(match(off));
    CHECK(!off.available() && !off.hits && !off.fallbacks && !off.saved);
    for (auto* mirror : {&mk, &mi}) {
        mirror->back() ^= 1;
        CHECK(match(live) == 0);
        mirror->back() ^= 1;
    }
    CHECK(!live.match(1, 1, synced, common, hashes, same));
    CHECK(!live.match(0, 2, synced, common, hashes, same));
    const auto rows = match(live);
    CHECK(rows == restored);
    CHECK(client.truncate_sequence(rows));
    synced.fill(rows);
    CHECK(client.solo_prefix_ready(synced));
    live.finish(rows);
    CHECK(live.hits == 1 && live.fallbacks == 0 && live.saved == restored);
    side.clear_log();
    CHECK(append(rows, prompt));
    std::array<uint32_t, kL> uploaded{};
    for (auto cmd : side.log()) {
        CHECK(cmd.opcode == uint16_t(Pro7Opcode::AppendKvChunk));
        CHECK(cmd.past_len == restored);
        uploaded.at(cmd.layer) += cmd.n_tokens;
    }
    for (auto n : uploaded) CHECK(n == 148);
    live.clamp_to(restored - 1);
    CHECK(match(live) == restored - block);
    live.clamp_to(0);
    CHECK(!live.available());
    const auto before = side.reset_rpcs();
    CHECK(client.truncate_sequence_lazy(0));
    CHECK(side.reset_rpcs() == before + 1 && side.log().back().past_len == 0);
    std::printf("before hits=%llu fb=%llu saved=%llu after hits=%llu fb=%llu saved=%llu tail=%u failed=%d\n",
        (unsigned long long)old.hits.load(), (unsigned long long)old.fallbacks.load(),
        (unsigned long long)old.saved.load(), (unsigned long long)live.hits.load(),
        (unsigned long long)live.fallbacks.load(), (unsigned long long)live.saved.load(), uploaded[0], g_fail);
    return g_fail ? 1 : 0;
}
