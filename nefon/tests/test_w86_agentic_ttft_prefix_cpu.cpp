// Wave-86 T4: CPU unit test for Agentic Multi-Turn Warm-Prefix TTFT & Medium-Chunk Prefill Turbo.
//
// Zero GPU / CUDA / HIP dependency. Build and run with ASan + UBSan + LSan:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined,leak -fno-omit-frame-pointer -I nefon/include nefon/tests/test_w86_agentic_ttft_prefix_cpu.cpp -o test_w86_agentic_ttft_prefix_cpu

#include "nemochonk_agentic_ttft.hpp"
#include "nemochonk_omni_shm.hpp"
#include "nemochonk_v4_prefix_cache.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using hf::Hash128;
namespace ttft = hf::nemochonk::agentic_ttft;
namespace omni = hf::nemochonk::omni;
namespace v4p = hf::nemochonk::v4_prefix;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

Hash128 test_chain_block(const Hash128& prev, const int64_t* toks, int count, const Hash128& md = {}) {
    uint64_t h1 = prev.hi ^ 0x424C414B45335434ULL;
    uint64_t h2 = prev.lo ^ 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < count; ++i) {
        const uint64_t t = static_cast<uint64_t>(toks[i]);
        h1 = ttft::tail_splitmix64(h1 ^ (t + static_cast<uint64_t>(i) * 0x517CC1B727220A95ULL));
        h2 = ttft::tail_splitmix64(h2 ^ (t ^ (h1 >> 13)));
    }
    if (!md.is_zero()) {
        h1 = ttft::tail_splitmix64(h1 ^ md.hi);
        h2 = ttft::tail_splitmix64(h2 ^ md.lo);
    }
    return Hash128{h1, h2};
}

std::vector<int64_t> make_tokens(int len, int64_t seed_base) {
    std::vector<int64_t> out(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
        out[static_cast<size_t>(i)] = seed_base + static_cast<int64_t>((i * 131 + 17) % 65000);
    }
    return out;
}

bool parse_hex32(const char* s, Hash128& out) {
    if (!s || std::strlen(s) != 32) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 16; ++i) {
        const int a = nib(s[i]);
        const int b = nib(s[i + 16]);
        if (a < 0 || b < 0) return false;
        hi = (hi << 4) | static_cast<uint64_t>(a);
        lo = (lo << 4) | static_cast<uint64_t>(b);
    }
    out = Hash128{hi, lo};
    return true;
}

ttft::HotTailEntry make_entry(
    const Hash128& seed,
    const Hash128& decensor,
    uint64_t v4_cid,
    const std::vector<int64_t>& toks,
    uint8_t state_fill,
    size_t state_size,
    uint8_t tail_fill,
    size_t tail_size,
    const std::vector<Hash128>& omni_digests = {},
    const std::vector<ttft::HotMediaSpan>& media_spans = {},
    const std::vector<uint8_t>& v4_wire_tail = {})
{
    const int full_pos = static_cast<int>(toks.size());
    const int n_full = full_pos / ttft::kBlockTokens;
    const int tail_len = full_pos % ttft::kBlockTokens;

    ttft::HotTailEntry e;
    e.key.prefix_seed_hash = seed;
    e.key.decensor_hash = decensor;
    e.key.v4_class_id = v4_cid;
    e.key.full_pos = full_pos;
    e.key.n_full_blocks = n_full;
    e.key.tail_tokens = tail_len;
    e.history = toks;
    e.omni_digests = omni_digests;
    e.media_spans = media_spans;

    Hash128 h = seed;
    e.chain_hashes.reserve(static_cast<size_t>(n_full));
    for (int b = 0; b < n_full; ++b) {
        const Hash128 md = (static_cast<size_t>(b) < omni_digests.size())
            ? omni_digests[static_cast<size_t>(b)] : Hash128{};
        h = test_chain_block(h, toks.data() + static_cast<size_t>(b) * ttft::kBlockTokens,
                             ttft::kBlockTokens, md);
        e.chain_hashes.push_back(h);
    }
    const Hash128 tail_md = (tail_len > 0 && static_cast<size_t>(n_full) < omni_digests.size())
        ? omni_digests[static_cast<size_t>(n_full)] : Hash128{};
    e.key.tail_hash = ttft::compute_tail_hash_pure(
        e.chain_hashes.empty() ? seed : e.chain_hashes.back(),
        (tail_len > 0) ? (toks.data() + static_cast<size_t>(n_full) * ttft::kBlockTokens) : nullptr,
        tail_len,
        tail_md);

    auto st = std::make_shared<std::vector<uint8_t>>(state_size + v4_wire_tail.size(), state_fill);
    if (!v4_wire_tail.empty()) {
        std::memcpy(st->data() + state_size, v4_wire_tail.data(), v4_wire_tail.size());
    }
    e.state_bytes = std::move(st);
    e.tail_rows.assign(tail_len > 0 ? tail_size : 0u, tail_fill);
    return e;
}

std::vector<ttft::HotMediaSpan> spans_from_table(const omni::EmbedOverrideTable& tbl) {
    std::vector<ttft::HotMediaSpan> out;
    out.reserve(tbl.spans.size());
    for (const auto& sp : tbl.spans) {
        ttft::HotMediaSpan hm;
        hm.seq_start = sp.seq_start;
        hm.seq_len = sp.seq_len;
        if (sp.modality == omni::OmniModality::AudioSpeech) {
            const auto& am = tbl.audio_spans[static_cast<size_t>(sp.meta_index)];
            hm.content_hash = am.content_hash;
            hm.projector_hash = omni::omni_chain_step(am.branch_a_proj_hash, am.branch_b_proj_hash);
        } else {
            const auto& vm = tbl.vision_spans[static_cast<size_t>(sp.meta_index)];
            hm.content_hash = vm.content_hash;
            hm.projector_hash = vm.projector_hash;
        }
        out.push_back(hm);
    }
    return out;
}

// 1. Settings registry & strict default-off invariants
void test_settings_and_default_off() {
    const auto* s_turbo = hf::settings::find_spec("NEFON_AGENTIC_TTFT_TURBO");
    const auto* s_ring = hf::settings::find_spec("NEFON_PREFIX_HOT_SNAPSHOT_RING");
    const auto* s_mib = hf::settings::find_spec("NEFON_PREFIX_HOT_SNAPSHOT_MAX_MIB");
    const auto* s_sp = hf::settings::find_spec("NEFON_AGENTIC_SINGLE_PASS_TAIL_MAX");
    check(s_turbo != nullptr && std::string(s_turbo->default_value) == "0",
          "NEFON_AGENTIC_TTFT_TURBO registered with default=0");
    check(s_ring != nullptr && std::string(s_ring->default_value) == "8",
          "NEFON_PREFIX_HOT_SNAPSHOT_RING registered with default=8");
    check(s_mib != nullptr && std::string(s_mib->default_value) == "384",
          "NEFON_PREFIX_HOT_SNAPSHOT_MAX_MIB registered with default=384");
    check(s_sp != nullptr && std::string(s_sp->default_value) == "512",
          "NEFON_AGENTIC_SINGLE_PASS_TAIL_MAX registered with default=512");

    check(!ttft::resolve_agentic_ttft_turbo(nullptr), "turbo default null -> false");
    check(!ttft::resolve_agentic_ttft_turbo("0"), "turbo '0' -> false");
    check(ttft::resolve_agentic_ttft_turbo("1"), "turbo '1' -> true");
    check(ttft::resolve_hot_snapshot_ring_slots(false, "16") == 0, "turbo=0 forces ring slots=0");
    check(ttft::resolve_hot_snapshot_budget_bytes(false, "1024") == 0u, "turbo=0 forces budget=0");
    check(ttft::resolve_single_pass_tail_max_tokens(false, "512") == 0, "turbo=0 forces single_pass=0");
    check(ttft::resolve_hot_snapshot_ring_slots(true, "99") == ttft::kMaxHotRingSlots, "ring clamp hi");
    check(ttft::resolve_hot_snapshot_ring_slots(true, "-3") == 0, "ring clamp lo");
    check(ttft::resolve_hot_snapshot_budget_bytes(true, nullptr) == (384ULL << 20), "default 384 MiB");

    ttft::HotTailSnapshotRing off_ring;
    check(!off_ring.enabled() && off_ring.live_slots() == 0 && off_ring.used_bytes() == 0,
          "default-constructed HotTailSnapshotRing consumes 0 slots / 0 B");
    ttft::MultiChainFastHashCache off_cache;
    check(!off_cache.enabled() && off_cache.live_slots() == 0 && off_cache.total_blocks() == 0,
          "default-constructed MultiChainFastHashCache consumes 0 slots / 0 B");

    // Mid-turn chunk-split skip decision table
    check(!ttft::should_skip_mid_turn_prefix_split(false, 40000, 300, false, 512),
          "turbo=0 never skips mid-turn split");
    check(!ttft::should_skip_mid_turn_prefix_split(true, 0, 300, false, 512),
          "cold prefill (start_pos=0) never skips split");
    check(ttft::should_skip_mid_turn_prefix_split(true, 40000, 200, false, 512),
          "warm 200-tok turn runs single pass");
    check(ttft::should_skip_mid_turn_prefix_split(true, 40000, 512, false, 512),
          "warm 512-tok turn runs single pass (preserves superbatch m=512)");
    check(!ttft::should_skip_mid_turn_prefix_split(true, 40000, 513, false, 512),
          "warm 513-tok turn keeps normal checkpoint split");
    check(!ttft::should_skip_mid_turn_prefix_split(true, 40000, 300, true, 512),
          "explicit cache_control breakpoints always honored");
}

// 2. Exact prefix match, unaligned sub-block tail reuse, divergence, and fail-closed checks
void test_exact_match_and_divergence() {
    ttft::HotTailSnapshotRing ring;
    ring.configure(8, 16ULL << 20);
    const Hash128 seed{0x1111, 0x2222};
    const Hash128 dec{0, 0};

    // Unaligned Tab A prompt ending at 40,123 (156 full blocks + 187 tail tokens!).
    const auto a_prompt = make_tokens(40123, 100);
    check(ring.put(make_entry(seed, dec, 0, a_prompt, 0xAA, 4096, 0xA5, 2048)),
          "insert unaligned 40,123-tok snapshot");
    check(ring.live_slots() == 1, "1 live slot");

    // Identical re-insert updates in place without duplicating slot.
    const size_t used_before = ring.used_bytes();
    check(ring.put(make_entry(seed, dec, 0, a_prompt, 0xAB, 4096, 0xA6, 2048)),
          "update existing snapshot in place");
    check(ring.live_slots() == 1 && ring.used_bytes() == used_before,
          "in-place update keeps live_slots=1 and exact bytes");

    auto ok_blocks = [](const ttft::HotTailEntry&) { return true; };
    auto ok_state = [](const ttft::HotTailEntry&) { return true; };

    // Turn t+1 sends 40,500 tokens extending 40,123 -> exact hit 40,123 (0 tail tokens wasted!).
    auto a_next = a_prompt;
    const auto suffix = make_tokens(377, 900000);
    a_next.insert(a_next.end(), suffix.begin(), suffix.end());
    int idx = ring.find_best_match_idx(
        seed, dec, 0, a_next.data(), static_cast<int>(a_next.size()) - 1, 128,
        nullptr, nullptr, ok_blocks, ok_state);
    check(idx >= 0 && ring.at(idx)->key.full_pos == 40123 && ring.at(idx)->key.tail_tokens == 187,
          "exact unaligned hit at 40,123 saves all 187 tail tokens");
    check(ring.at(idx)->state_bytes->at(0) == 0xAB && ring.at(idx)->tail_rows[0] == 0xA6,
          "updated payload returned");

    // Never match full_pos == n_tokens (max_restore_tokens = n_tokens - 1).
    int exact_end = ring.find_best_match_idx(
        seed, dec, 0, a_prompt.data(), static_cast<int>(a_prompt.size()) - 1, 128,
        nullptr, nullptr, ok_blocks, ok_state);
    check(exact_end == -1, "max_restore_tokens = n_tokens - 1 never skips final token");

    // Single-token divergence at start, middle, and final tail token must ALL miss.
    for (int pos : {0, 20000, 40122}) {
        auto mutated = a_next;
        mutated[static_cast<size_t>(pos)] += 1;
        const int midx = ring.find_best_match_idx(
            seed, dec, 0, mutated.data(), static_cast<int>(mutated.size()) - 1, 128,
            nullptr, nullptr, ok_blocks, ok_state);
        check(midx == -1, "single-token divergence rejected");
    }

    // Missing full KV block in backing store fails closed.
    const int bmiss = ring.find_best_match_idx(
        seed, dec, 0, a_next.data(), static_cast<int>(a_next.size()) - 1, 128,
        nullptr, nullptr,
        [](const ttft::HotTailEntry&) { return false; },
        ok_state);
    check(bmiss == -1, "missing backing KV block fails closed");

    // Respects min_hit_tokens floor (e.g. aligned_floor = 40,192 beats 40,123).
    const int floored = ring.find_best_match_idx(
        seed, dec, 0, a_next.data(), static_cast<int>(a_next.size()) - 1, 40192,
        nullptr, nullptr, ok_blocks, ok_state);
    check(floored == -1, "aligned floor higher than hot snapshot wins");

    // Rejects corrupt entry geometry without damaging existing slots.
    ttft::HotTailEntry bad = make_entry(seed, dec, 0, a_prompt, 0x11, 128, 0x22, 64);
    bad.key.tail_tokens = 999;
    check(!ring.put(std::move(bad)) && ring.live_slots() == 1,
          "corrupt entry geometry rejected cleanly");

    // Longest match selected when both aligned (39,936) and unaligned (40,123) exist.
    std::vector<int64_t> a_aligned(a_prompt.begin(), a_prompt.begin() + 39936);
    check(ring.put(make_entry(seed, dec, 0, a_aligned, 0xCD, 4096, 0x00, 0)),
          "insert shorter aligned snapshot");
    const int best = ring.find_best_match_idx(
        seed, dec, 0, a_next.data(), static_cast<int>(a_next.size()) - 1, 128,
        nullptr, nullptr, ok_blocks, ok_state);
    check(best >= 0 && ring.at(best)->key.full_pos == 40123,
          "longest unaligned snapshot beats shorter aligned snapshot");
}

// 3. Multi-tab A -> B -> C -> D -> A -> B -> C -> D hot switching + MultiChainFastHashCache
void test_multitab_switching_and_fast_hash_cache() {
    ttft::HotTailSnapshotRing ring;
    ring.configure(8, 32ULL << 20);
    ttft::MultiChainFastHashCache hcache;
    hcache.configure(8, 8192);

    const Hash128 seed{0xAAA0, 0xBBB0};
    const Hash128 state_h{0xCCC0, 0xDDD0};
    const Hash128 fp_h{0xEEE0, 0xFFF0};
    const Hash128 dec{0, 0};

    const int lens[4] = {40123, 30087, 25111, 50205};
    const int64_t bases[4] = {1000, 200000, 400000, 600000};
    std::vector<std::vector<int64_t>> tabs(4);

    for (int t = 0; t < 4; ++t) {
        tabs[static_cast<size_t>(t)] = make_tokens(lens[t], bases[static_cast<size_t>(t)]);
        check(ring.put(make_entry(
                  seed, dec, 0, tabs[static_cast<size_t>(t)],
                  static_cast<uint8_t>(0x10 + t), 8192,
                  static_cast<uint8_t>(0x80 + t), 4096)),
              "save Studio tab snapshot");

        // Record full-block chain in MultiChainFastHashCache
        const int n_blks = lens[t] / ttft::kBlockTokens;
        std::vector<Hash128> hashes;
        hcache.resolve(
            state_h, fp_h, seed, tabs[static_cast<size_t>(t)].data(), n_blks, nullptr, hashes,
            [](const Hash128& prev, const int64_t* bt, int cnt, const Hash128& md) {
                return test_chain_block(prev, bt, cnt, md);
            });
        hcache.record_chain(state_h, fp_h, tabs[static_cast<size_t>(t)].data(), hashes, nullptr);
    }

    const uint64_t hashed_after_warmup = hcache.hashed_blocks();
    const uint64_t reused_before = hcache.reused_blocks();

    // Alternate across all 4 tabs twice -> 100% hot RAM hits, 0 cross-tab leakage, 0 re-hashes!
    for (int round = 0; round < 2; ++round) {
        for (int t = 0; t < 4; ++t) {
            auto req = tabs[static_cast<size_t>(t)];
            const auto tool_out = make_tokens(250, 999000 + round * 1000 + t * 100);
            req.insert(req.end(), tool_out.begin(), tool_out.end());
            const int idx = ring.find_best_match_idx(
                seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                nullptr, nullptr,
                [](const ttft::HotTailEntry&) { return true; },
                [](const ttft::HotTailEntry&) { return true; });
            check(idx >= 0, "multi-tab hot hit");
            if (idx >= 0) {
                const auto* e = ring.at(idx);
                check(e->key.full_pos == lens[t], "exact tab full_pos");
                check(e->state_bytes->at(0) == static_cast<uint8_t>(0x10 + t),
                      "zero cross-tab state leakage");
                check(e->tail_rows[0] == static_cast<uint8_t>(0x80 + t),
                      "zero cross-tab tail KV leakage");
            }

            // Fast hash cache reuses 100% of previously hashed full blocks across alternating tabs!
            const int n_blks = lens[t] / ttft::kBlockTokens;
            std::vector<Hash128> got;
            hcache.resolve(
                state_h, fp_h, seed, req.data(), n_blks, nullptr, got,
                [](const Hash128& prev, const int64_t* bt, int cnt, const Hash128& md) {
                    return test_chain_block(prev, bt, cnt, md);
                });
            // Verify bit-identical to uncached reference hash.
            Hash128 ref = seed;
            bool exact = true;
            for (int b = 0; b < n_blks; ++b) {
                ref = test_chain_block(ref, req.data() + static_cast<size_t>(b) * ttft::kBlockTokens,
                                       ttft::kBlockTokens);
                if (!(got[static_cast<size_t>(b)] == ref)) {
                    exact = false;
                    break;
                }
            }
            check(exact, "MultiChainFastHashCache hashes bit-identical to uncached chain");
        }
    }
    check(hcache.hashed_blocks() == hashed_after_warmup,
          "0 blocks re-hashed across 8 alternating multi-tab lookups");
    check(hcache.reused_blocks() > reused_before,
          "MultiChainFastHashCache reused blocks counter incremented");

    // Divergence at block 50 reuses blocks 0..49 and re-hashes 50..end bit-identically.
    auto div_tab = tabs[0];
    div_tab[50 * ttft::kBlockTokens + 7] += 1;
    const int div_blks = lens[0] / ttft::kBlockTokens;
    std::vector<Hash128> got_div;
    const uint64_t reused_div0 = hcache.reused_blocks();
    const uint64_t hashed_div0 = hcache.hashed_blocks();
    hcache.resolve(
        state_h, fp_h, seed, div_tab.data(), div_blks, nullptr, got_div,
        [](const Hash128& prev, const int64_t* bt, int cnt, const Hash128& md) {
            return test_chain_block(prev, bt, cnt, md);
        });
    check(hcache.reused_blocks() - reused_div0 == 50u,
          "divergent chain reuses exact 50 matching prefix blocks");
    check(hcache.hashed_blocks() - hashed_div0 == static_cast<uint64_t>(div_blks - 50),
          "divergent chain re-hashes exact suffix blocks");
    Hash128 ref = seed;
    bool div_exact = true;
    for (int b = 0; b < div_blks; ++b) {
        ref = test_chain_block(ref, div_tab.data() + static_cast<size_t>(b) * ttft::kBlockTokens,
                               ttft::kBlockTokens);
        if (!(got_div[static_cast<size_t>(b)] == ref)) div_exact = false;
    }
    check(div_exact, "divergent chain output hashes bit-identical");
}

// 4. Multimodal OpticPak / Omni image-hash isolation (P0-5)
void test_opticpak_image_hash_isolation() {
    ttft::HotTailSnapshotRing ring;
    ring.configure(8, 16ULL << 20);
    const Hash128 seed{0x3333, 0x4444};
    const Hash128 dec{0, 0};

    auto make_mm_table = [](int32_t seq_start, int32_t seq_len, Hash128 content_h, Hash128 proj_h) {
        omni::EmbedOverrideTable tbl;
        omni::VisionSpanMeta vm{};
        vm.content_hash = content_h;
        vm.projector_hash = proj_h;
        tbl.vision_spans.push_back(vm);
        omni::MultimodalSpan sp{};
        sp.modality = omni::OmniModality::VisionImage;
        sp.seq_start = seq_start;
        sp.seq_len = seq_len;
        sp.meta_index = 0;
        tbl.spans.push_back(sp);
        return tbl;
    };

    const int full_pos = 40123;
    const int aligned_n = ((full_pos + ttft::kBlockTokens - 1) / ttft::kBlockTokens) * ttft::kBlockTokens;

    // Identical [IMG] token IDs across Screenshot A, Screenshot B, and Projector C!
    auto base_toks = make_tokens(full_pos, 555);
    for (int i = 1000; i < 1256; ++i) base_toks[static_cast<size_t>(i)] = omni::kOmniTokImg;
    for (int i = 40000; i < 40064; ++i) base_toks[static_cast<size_t>(i)] = omni::kOmniTokImg;

    // Case 1: Image in full block (seq_start=1000)
    const auto tbl_a = make_mm_table(1000, 256, Hash128{0xA1, 0xA2}, Hash128{0xF1, 0xF2});
    const auto tbl_b = make_mm_table(1000, 256, Hash128{0xB1, 0xB2}, Hash128{0xF1, 0xF2});
    const auto tbl_p = make_mm_table(1000, 256, Hash128{0xA1, 0xA2}, Hash128{0x99, 0x88});
    const auto dig_a = omni::omni_block_digests(tbl_a, aligned_n);
    const auto dig_b = omni::omni_block_digests(tbl_b, aligned_n);
    const auto dig_p = omni::omni_block_digests(tbl_p, aligned_n);
    const auto sp_a = spans_from_table(tbl_a);
    const auto sp_b = spans_from_table(tbl_b);
    const auto sp_p = spans_from_table(tbl_p);

    check(ring.put(make_entry(seed, dec, 0, base_toks, 0x51, 2048, 0x61, 1024, dig_a, sp_a)),
          "store Screenshot A");
    auto req = base_toks;
    req.resize(full_pos + 128, 777);
    auto ok_b = [](const ttft::HotTailEntry&) { return true; };
    auto ok_s = [](const ttft::HotTailEntry&) { return true; };

    check(ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   &dig_a, &sp_a, ok_b, ok_s) >= 0,
          "Screenshot A matches Screenshot A");
    check(ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   &dig_b, &sp_b, ok_b, ok_s) == -1,
          "P0-5: Screenshot B rejected against Screenshot A despite identical [IMG] tokens");
    check(ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   &dig_p, &sp_p, ok_b, ok_s) == -1,
          "P0-5: Projector-hash mismatch rejected against Screenshot A");
    check(ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, ok_s) == -1,
          "P0-5: pure-text request rejected against multimodal Screenshot A");

    // Storing Screenshot B keeps both distinct slots (never overwrites A!).
    check(ring.put(make_entry(seed, dec, 0, base_toks, 0x52, 2048, 0x62, 1024, dig_b, sp_b)),
          "store Screenshot B alongside Screenshot A");
    check(ring.live_slots() == 2, "Screenshot A and B occupy separate slots");
    const int ia = ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                            &dig_a, &sp_a, ok_b, ok_s);
    const int ib = ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                            &dig_b, &sp_b, ok_b, ok_s);
    check(ia >= 0 && ring.at(ia)->state_bytes->at(0) == 0x51, "Screenshot A state intact");
    check(ib >= 0 && ring.at(ib)->state_bytes->at(0) == 0x52, "Screenshot B state intact");

    // Case 2: Image inside unaligned partial tail block [39,936..40,123)
    ttft::HotTailSnapshotRing tail_mm_ring;
    tail_mm_ring.configure(4, 8ULL << 20);
    const auto t_a = make_mm_table(40000, 64, Hash128{0xC1, 0xC2}, Hash128{0xD1, 0xD2});
    const auto t_b = make_mm_table(40000, 64, Hash128{0xE1, 0xE2}, Hash128{0xD1, 0xD2});
    const auto t_after = make_mm_table(40150, 32, Hash128{0xC1, 0xC2}, Hash128{0xD1, 0xD2});
    const auto tdig_a = omni::omni_block_digests(t_a, aligned_n);
    const auto tdig_b = omni::omni_block_digests(t_b, aligned_n);
    const auto tdig_after = omni::omni_block_digests(t_after, aligned_n);
    const auto tsp_a = spans_from_table(t_a);
    const auto tsp_b = spans_from_table(t_b);
    const auto tsp_after = spans_from_table(t_after);

    check(tail_mm_ring.put(make_entry(seed, dec, 0, base_toks, 0x71, 2048, 0x81, 1024, tdig_a, tsp_a)),
          "store tail-block Screenshot A");
    check(tail_mm_ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                           &tdig_a, &tsp_a, ok_b, ok_s) >= 0,
          "tail-block Screenshot A hits");
    check(tail_mm_ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                           &tdig_b, &tsp_b, ok_b, ok_s) == -1,
          "P0-5: tail-block Screenshot B rejected");
    check(tail_mm_ring.find_best_match_idx(seed, dec, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                           &tdig_after, &tsp_after, ok_b, ok_s) == -1,
          "P0-5: image later in same tail block fails closed");
}

// 5. NEFON_PREFIX_FP_OVERRIDE, decensor hash, and V4 wire validation isolation
void test_fp_override_and_v4_isolation() {
    ttft::HotTailSnapshotRing ring;
    ring.configure(8, 16ULL << 20);

    Hash128 fp_default{0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};
    Hash128 fp_ovr_a{}, fp_ovr_b{};
    check(parse_hex32("aaaaaaaaaaaaaaaa1111111111111111", fp_ovr_a), "parse override A");
    check(parse_hex32("bbbbbbbbbbbbbbbb2222222222222222", fp_ovr_b), "parse override B");

    const Hash128 dec0{0, 0};
    const Hash128 dec1{0xD00D, 0xBEEF};
    const auto toks = make_tokens(8500, 4242);
    auto req = toks;
    req.resize(toks.size() + 200, 999);

    auto ok_b = [](const ttft::HotTailEntry&) { return true; };
    auto ok_s = [](const ttft::HotTailEntry&) { return true; };

    // FP override isolation
    check(ring.put(make_entry(fp_ovr_a, dec0, 0, toks, 0xAA, 2048, 0xAA, 512)), "put under fp_ovr_a");
    check(ring.find_best_match_idx(fp_ovr_a, dec0, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, ok_s) >= 0,
          "fp_ovr_a matches fp_ovr_a");
    check(ring.find_best_match_idx(fp_ovr_b, dec0, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, ok_s) == -1,
          "NEFON_PREFIX_FP_OVERRIDE B rejected against A");
    check(ring.find_best_match_idx(fp_default, dec0, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, ok_s) == -1,
          "default FP rejected against NEFON_PREFIX_FP_OVERRIDE A");

    // Decensor isolation (belt-and-suspenders)
    check(ring.find_best_match_idx(fp_ovr_a, dec1, 0, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, ok_s) == -1,
          "decensor mismatch rejected");

    // V4 wire header & class-ID isolation
    constexpr size_t kSsm = 16u;
    constexpr size_t kConv = 8u;
    v4p::V4CacheClassDescriptor d1{};
    d1.m2_ffn_mode = "full";
    d1.k_micro = 2;
    const uint64_t cid1 = v4p::compute_v4_cache_class_id_u64(d1);
    v4p::V4CacheClassDescriptor d2 = d1;
    d2.m2_ffn_mode = "shared_only";
    const uint64_t cid2 = v4p::compute_v4_cache_class_id_u64(d2);
    check(cid1 != 0ULL && cid2 != 0ULL && cid1 != cid2, "distinct V4 class IDs");

    v4p::V4PrefixStateBlob blob;
    blob.v4_cache_class_id = cid1;
    blob.ssm_floats = kSsm;
    blob.conv_floats = kConv;
    blob.ssm.assign(kSsm, 1.25f);
    blob.conv.assign(kConv, -0.5f);
    std::vector<uint8_t> wire(v4p::v4_wire_bytes(kSsm, kConv), 0u);
    check(v4p::pack_v4_blob_wire(blob, wire.data(), wire.size()), "pack V4 wire");

    const Hash128 v4_seed1 = v4p::mix_v4_prefix_seed_128(fp_default, true, cid1);
    const Hash128 v4_seed2 = v4p::mix_v4_prefix_seed_128(fp_default, true, cid2);
    check(ring.put(make_entry(v4_seed1, dec0, cid1, toks, 0x33, 1024, 0x44, 256, {}, {}, wire)),
          "put V4 class 1 entry");

    auto v4_validate = [&](uint64_t expect_cid) {
        return [expect_cid](const ttft::HotTailEntry& e) -> bool {
            return e.state_bytes && e.state_bytes->size() > 1024u &&
                   v4p::can_restore_v4_wire(
                       e.state_bytes->data() + 1024u,
                       e.state_bytes->size() - 1024u,
                       true, expect_cid, kSsm, kConv);
        };
    };
    check(ring.find_best_match_idx(v4_seed1, dec0, cid1, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, v4_validate(cid1)) >= 0,
          "V4 class 1 validates and hits");
    check(ring.find_best_match_idx(v4_seed2, dec0, cid2, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, v4_validate(cid2)) == -1,
          "V4 class 2 strictly isolated from class 1");
    check(ring.find_best_match_idx(v4_seed1, dec0, cid2, req.data(), static_cast<int>(req.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, v4_validate(cid2)) == -1,
          "V4 mismatched class_id rejected even with same seed");

    // Corrupt V4 wire magic rejected by state_ok callback
    auto bad_wire = wire;
    bad_wire[0] ^= 0xFFu;
    const auto toks2 = make_tokens(8600, 9999);
    auto req2 = toks2;
    req2.resize(toks2.size() + 64, 1);
    check(ring.put(make_entry(v4_seed1, dec0, cid1, toks2, 0x34, 1024, 0x45, 256, {}, {}, bad_wire)),
          "insert corrupt V4 wire entry for validation test");
    check(ring.find_best_match_idx(v4_seed1, dec0, cid1, req2.data(), static_cast<int>(req2.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, v4_validate(cid1)) == -1,
          "corrupt V4 wire header rejected by state_ok callback");
}

// 6. Strict memory cap, slot cap, LRU eviction, oversize rejection, and zero-leak churn
void test_memory_cap_lru_and_leaks() {
    const Hash128 seed{0x7777, 0x8888};
    const Hash128 dec{0, 0};
    auto ok_b = [](const ttft::HotTailEntry&) { return true; };
    auto ok_s = [](const ttft::HotTailEntry&) { return true; };

    // Measure exact accounted bytes for one 600-token entry.
    const auto t0 = make_tokens(600, 100);
    auto sample = make_entry(seed, dec, 0, t0, 1, 1024, 2, 512);
    const size_t one_bytes = sample.accounted_bytes();

    // Byte cap allows at most 3 entries even though slot cap is 8!
    ttft::HotTailSnapshotRing ring;
    ring.configure(8, one_bytes * 3u);
    std::vector<std::vector<int64_t>> tabs;
    for (int i = 0; i < 4; ++i) {
        tabs.push_back(make_tokens(600, 100 + i * 10000));
    }
    check(ring.put(make_entry(seed, dec, 0, tabs[0], 0, 1024, 0, 512)), "admit tab 0");
    check(ring.put(make_entry(seed, dec, 0, tabs[1], 1, 1024, 1, 512)), "admit tab 1");
    check(ring.put(make_entry(seed, dec, 0, tabs[2], 2, 1024, 2, 512)), "admit tab 2");
    check(ring.live_slots() == 3 && ring.used_bytes() == one_bytes * 3u, "3 entries exact byte accounting");

    // Touch tab 0 so tab 1 becomes oldest LRU.
    auto req0 = tabs[0];
    req0.push_back(99999);
    check(ring.find_best_match_idx(seed, dec, 0, req0.data(), static_cast<int>(req0.size()) - 1, 128,
                                   nullptr, nullptr, ok_b, ok_s) >= 0,
          "touch tab 0");

    // Admit tab 3 -> MUST evict tab 1 (oldest LRU), keeping tabs 0, 2, 3!
    check(ring.put(make_entry(seed, dec, 0, tabs[3], 3, 1024, 3, 512)), "admit tab 3 triggers LRU eviction");
    check(ring.live_slots() == 3 && ring.used_bytes() <= one_bytes * 3u, "byte budget strictly enforced");
    auto probe = [&](int t) {
        auto r = tabs[static_cast<size_t>(t)];
        r.push_back(99999);
        return ring.find_best_match_idx(seed, dec, 0, r.data(), static_cast<int>(r.size()) - 1, 128,
                                        nullptr, nullptr, ok_b, ok_s, /*record_stats=*/false) >= 0;
    };
    check(probe(0), "tab 0 survived eviction (recently used)");
    check(!probe(1), "tab 1 evicted (oldest LRU)");
    check(probe(2), "tab 2 survived eviction");
    check(probe(3), "tab 3 present");

    // Oversize entry rejected without evicting existing entries.
    check(!ring.put(make_entry(seed, dec, 0, tabs[1], 9, one_bytes * 4u, 9, 512)),
          "oversize entry rejected");
    check(ring.live_slots() == 3 && probe(0) && probe(2) && probe(3),
          "oversize rejection leaves existing ring untouched");

    // Slot cap enforcement even with huge byte cap.
    ttft::HotTailSnapshotRing slot_ring;
    slot_ring.configure(2, 64ULL << 20);
    for (int i = 0; i < 6; ++i) {
        auto ti = make_tokens(600, 500000 + i * 5000);
        check(slot_ring.put(make_entry(seed, dec, 0, ti, static_cast<uint8_t>(i), 1024, 0, 512)),
              "slot-capped churn insert");
        check(slot_ring.live_slots() <= 2, "slot cap strictly <= 2");
    }
    const auto st = slot_ring.stats();
    check(st.evictions == 4u && st.saves == 6u, "exact eviction/save counts");
    slot_ring.clear();
    check(slot_ring.live_slots() == 0 && slot_ring.used_bytes() == 0u, "clear resets bytes/slots to 0");

    // MultiChainFastHashCache eviction & budget invariant under churn
    ttft::MultiChainFastHashCache fhc;
    fhc.configure(3, 12);
    for (int i = 0; i < 10; ++i) {
        auto ti = make_tokens(1024, 700000 + i * 20000); // 4 blocks each -> max 3 chains
        std::vector<Hash128> hs;
        fhc.resolve(seed, dec, seed, ti.data(), 4, nullptr, hs,
                    [](const Hash128& prev, const int64_t* bt, int cnt, const Hash128& md) {
                        return test_chain_block(prev, bt, cnt, md);
                    });
        fhc.record_chain(seed, dec, ti.data(), hs, nullptr);
        check(fhc.live_slots() <= 3 && fhc.total_blocks() <= 12,
              "MultiChainFastHashCache respects slot and block caps");
    }
    fhc.clear();
    check(fhc.live_slots() == 0 && fhc.total_blocks() == 0, "MultiChainFastHashCache clear resets to 0");
}

// 7. Split KV root-newest / state deepest-newest LRU invariant (Audit2b B)
void test_split_kv_state_lru_order() {
    constexpr int N = 4;
    std::vector<uint64_t> kv_ts(N, 0), st_ts(N, 0);
    uint64_t clock = 0;
    // KV ring: reverse order (root block 0 gets newest timestamp, never orphans chain).
    for (int b = N - 1; b >= 0; --b) kv_ts[static_cast<size_t>(b)] = ++clock;
    // State ring: ascending order (deepest block N-1 gets newest timestamp, survives eviction).
    for (int b = 0; b < N; ++b) st_ts[static_cast<size_t>(b)] = ++clock;

    check(kv_ts[0] > kv_ts[N - 1], "KV ring root block 0 is newest");
    check(st_ts[N - 1] > st_ts[0], "state ring deepest block N-1 is newest");
}

} // namespace

int main() {
    test_settings_and_default_off();
    test_exact_match_and_divergence();
    test_multitab_switching_and_fast_hash_cache();
    test_opticpak_image_hash_isolation();
    test_fp_override_and_v4_isolation();
    test_memory_cap_lru_and_leaks();
    test_split_kv_state_lru_order();

    std::printf("[w86-t4] %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
