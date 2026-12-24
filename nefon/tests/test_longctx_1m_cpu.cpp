// Wave-4C pure-CPU + ASan/UBSan test for nemochonk_1m_safety.hpp:
// native 1M..8M addressing safety, long-context budget policy, per-head alpha
// parser, HTTP payload clamp and prefix-capture guard planning.
//
// Standalone build (0 % GPU):
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
//       -I <repo>/nefon/include nefon/tests/test_longctx_1m_cpu.cpp
//       -o /tmp/test_longctx_1m_asan -lpthread && /tmp/test_longctx_1m_asan

#include "nemochonk_1m_safety.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace hs = hf::nemochonk;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

static std::string join_csv(const std::vector<std::string>& toks) {
    std::string out;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) out += ',';
        out += toks[i];
    }
    return out;
}

static std::vector<std::string> repeat_tok(const char* tok, size_t n) {
    return std::vector<std::string>(n, tok);
}

// ============================================================================
// Constants
// ============================================================================
static void test_constants() {
    check(hs::kNative1MSeqLen == 1048576, "kNative1MSeqLen == 1 Mi tokens");
    check(hs::kExtrap4MSeqLen == 4194304, "kExtrap4MSeqLen == 4 Mi tokens");
    check(hs::kExtrap8MSeqLen == 8388608, "kExtrap8MSeqLen == 8 Mi tokens");
    check(hs::kWsl2ZeroCopyCapBytes == 6144ULL * 1024ULL * 1024ULL,
          "kWsl2ZeroCopyCapBytes == 6144 MiB (6.00 GiB d3dkmthk cap)");
    check(hs::kWsl2ZeroCopyCapBytes == 6442450944ULL,
          "kWsl2ZeroCopyCapBytes literal 6,442,450,944");
    check(hs::kPerHeadAlphaDefaultN0 == 262144, "default per-head alpha N0 == 256 Ki");
    check(hs::kHttpMinPayloadMaxMiB == 64ULL, "HTTP payload clamp min == 64 MiB");
    check(hs::kHttpMaxPayloadMaxMiB == 512ULL, "HTTP payload clamp max == 512 MiB");
    check(hs::kPrefixCaptureBatchBlks == 128ULL, "prefix capture batch cap == 128");
    check(hs::kPerHeadAlphaMin == 1e-4f, "kPerHeadAlphaMin == 1e-4");
    check(hs::kPerHeadAlphaMax == 64.0f, "kPerHeadAlphaMax == 64.0");
}

// ============================================================================
// Overflow-safe size arithmetic
// ============================================================================
static void test_safe_arith() {
    size_t out = 999;
    const size_t SZMAX = std::numeric_limits<size_t>::max();

    check(hs::safe_mul_size(6, 7, out) && out == 42, "safe_mul 6*7 == 42");
    check(hs::safe_mul_size(0, 5, out) && out == 0, "safe_mul 0*5 == 0");
    check(hs::safe_mul_size(5, 0, out) && out == 0, "safe_mul 5*0 == 0");
    check(hs::safe_mul_size(0, 0, out) && out == 0, "safe_mul 0*0 == 0");
    check(hs::safe_mul_size(1048576, 240, out) && out == 251658240ULL,
          "safe_mul 1M*240 exact");
    check(hs::safe_mul_size(1, SZMAX, out) && out == SZMAX, "safe_mul 1*SIZE_MAX ok");
    check(hs::safe_mul_size(2, SZMAX / 2, out) && out == SZMAX - 1,
          "safe_mul 2*(SIZE_MAX/2) == SIZE_MAX-1");
    out = 999;
    check(!hs::safe_mul_size(SZMAX / 2, 4, out) && out == 0,
          "safe_mul overflow (SIZE_MAX/2)*4 -> false, out=0");
    out = 999;
    check(!hs::safe_mul_size(SZMAX, 2, out) && out == 0,
          "safe_mul overflow SIZE_MAX*2 -> false, out=0");
    out = 999;
    check(!hs::safe_mul_size(SZMAX, SZMAX, out) && out == 0,
          "safe_mul overflow SIZE_MAX*SIZE_MAX -> false, out=0");

    check(hs::safe_add_size(3, 4, out) && out == 7, "safe_add 3+4 == 7");
    check(hs::safe_add_size(0, 0, out) && out == 0, "safe_add 0+0 == 0");
    check(hs::safe_add_size(SZMAX, 0, out) && out == SZMAX, "safe_add SIZE_MAX+0 ok");
    check(hs::safe_add_size(SZMAX - 5, 5, out) && out == SZMAX,
          "safe_add (SIZE_MAX-5)+5 == SIZE_MAX");
    out = 999;
    check(!hs::safe_add_size(SZMAX, 1, out) && out == 0,
          "safe_add overflow SIZE_MAX+1 -> false, out=0");
    out = 999;
    check(!hs::safe_add_size(SZMAX - 5, 6, out) && out == 0,
          "safe_add overflow (SIZE_MAX-5)+6 -> false, out=0");
}

// ============================================================================
// 64-bit addressing helpers (no 32-bit wrap at 8M)
// ============================================================================
static void test_addressing() {
    // dsa_layer_stride_bytes
    check(hs::dsa_layer_stride_bytes(8388608, 240) == 2013265920ULL,
          "stride 8M*240 == 2,013,265,920");
    check(hs::dsa_layer_stride_bytes(1048576, 240) == 251658240ULL,
          "stride 1M*240 == 251,658,240");
    check(hs::dsa_layer_stride_bytes(1048576, 132) == 138412032ULL,
          "stride 1M*132 == 138,412,032");
    check(hs::dsa_layer_stride_bytes(0, 240) == 0, "stride seq=0 -> 0");
    check(hs::dsa_layer_stride_bytes(-5, 240) == 0, "stride seq<0 -> 0");
    check(hs::dsa_layer_stride_bytes(100, 0) == 0, "stride row_bytes=0 -> 0");

    // dsa_cache_offset_bytes: layer=7, pos=8388607, row=240 at 8M must not wrap 32-bit
    check(hs::dsa_cache_offset_bytes(7, 8388607, 8388608, 240) == 16106127120ULL,
          "offset L7 pos8M-1 row240 == 16,106,127,120 (>2^32, exact 64-bit)");
    check(hs::dsa_cache_offset_bytes(0, 8388607, 8388608, 240) == 2013265680ULL,
          "offset pos-only 8M-1 == 2,013,265,680");
    check(hs::dsa_cache_offset_bytes(0, 0, 8388608, 240) == 0, "offset origin -> 0");
    check(hs::dsa_cache_offset_bytes(3, 100, 1048576, 132) == 415249296ULL,
          "offset L3 pos100 1M row132 == 415,249,296");
    check(hs::dsa_cache_offset_bytes(-1, 0, 100, 240) == 0, "offset layer<0 -> 0");
    check(hs::dsa_cache_offset_bytes(0, -1, 100, 240) == 0, "offset pos<0 -> 0");
    check(hs::dsa_cache_offset_bytes(0, 0, 0, 240) == 0, "offset seq=0 -> 0");
    check(hs::dsa_cache_offset_bytes(0, 0, -5, 240) == 0, "offset seq<0 -> 0");
    check(hs::dsa_cache_offset_bytes(0, 0, 100, 0) == 0, "offset row_bytes=0 -> 0");

    // dsa_score_offset_elems
    check(hs::dsa_score_offset_elems(8388607, 8388607, 8388608) == 70368744177663ULL,
          "score offset (8M-1,8M-1,8M) == 2^46-1 exact");
    check(hs::dsa_score_offset_elems(5, 7, 100) == 507, "score offset 5*100+7 == 507");
    check(hs::dsa_score_offset_elems(0, 0, 100) == 0, "score offset origin -> 0");
    check(hs::dsa_score_offset_elems(-1, 0, 10) == 0, "score q_row<0 -> 0");
    check(hs::dsa_score_offset_elems(0, -1, 10) == 0, "score k_col<0 -> 0");
    check(hs::dsa_score_offset_elems(0, 0, 0) == 0, "score stride=0 -> 0");
}

// ============================================================================
// dsa_split_kv_range: contiguous non-overlapping union == [0, n_sel)
// ============================================================================
static void test_dsa_split_kv_range() {
    const int n_sel_values[] = {0, 1, 2048};
    for (int n_sel : n_sel_values) {
        for (int num_splits = 1; num_splits <= 8; ++num_splits) {
            const std::string tag = "n_sel=" + std::to_string(n_sel) +
                                    " splits=" + std::to_string(num_splits);
            int prev_end = 0;
            bool contiguous = true;
            int union_begin = -1;
            int union_end = -1;
            for (int split_id = 0; split_id < num_splits; ++split_id) {
                int kb = -1, ke = -1;
                hs::dsa_split_kv_range(n_sel, split_id, num_splits, kb, ke);
                check(kb >= 0 && ke >= kb && ke <= n_sel,
                      "split bounds " + tag + " id=" + std::to_string(split_id));
                if (split_id == 0) {
                    if (kb != 0) contiguous = false;
                    union_begin = kb;
                } else if (kb != prev_end) {
                    contiguous = false; // gap or overlap vs previous split
                }
                prev_end = ke;
                union_end = ke;
            }
            check(contiguous, "split contiguous non-overlapping " + tag);
            check(union_begin == 0 && union_end == n_sel,
                  "split union == [0,n_sel) " + tag);
        }
    }

    // Degenerate clauses
    int kb = -1, ke = -1;
    hs::dsa_split_kv_range(0, 0, 4, kb, ke);
    check(kb == 0 && ke == 0, "split n_sel=0 -> [0,0)");
    hs::dsa_split_kv_range(-5, 2, 4, kb, ke);
    check(kb == 0 && ke == 0, "split n_sel<0 -> [0,0)");
    hs::dsa_split_kv_range(2048, 0, 1, kb, ke);
    check(kb == 0 && ke == 2048, "split num_splits=1 -> full range");
    hs::dsa_split_kv_range(2048, 5, 1, kb, ke);
    check(kb == 0 && ke == 2048, "split num_splits=1 ignores split_id");
    hs::dsa_split_kv_range(2048, 0, 0, kb, ke);
    check(kb == 0 && ke == 2048, "split num_splits=0 -> full range");
    hs::dsa_split_kv_range(2048, 3, -2, kb, ke);
    check(kb == 0 && ke == 2048, "split num_splits<0 -> full range");

    // Exact split points
    hs::dsa_split_kv_range(2048, 0, 2, kb, ke);
    check(kb == 0 && ke == 1024, "split 2048/2 id0 == [0,1024)");
    hs::dsa_split_kv_range(2048, 1, 2, kb, ke);
    check(kb == 1024 && ke == 2048, "split 2048/2 id1 == [1024,2048)");
    hs::dsa_split_kv_range(2048, 0, 4, kb, ke);
    check(kb == 0 && ke == 512, "split 2048/4 id0 == [0,512)");
    hs::dsa_split_kv_range(2048, 3, 4, kb, ke);
    check(kb == 1536 && ke == 2048, "split 2048/4 id3 == [1536,2048)");
    hs::dsa_split_kv_range(2048, 0, 3, kb, ke);
    check(kb == 0 && ke == 682, "split 2048/3 id0 == [0,682)");
    hs::dsa_split_kv_range(2048, 2, 3, kb, ke);
    check(kb == 1365 && ke == 2048, "split 2048/3 id2 == [1365,2048)");
}

// ============================================================================
// dsa_stream_index_key_blocks
// ============================================================================
static void test_stream_index_key_blocks() {
    check(hs::dsa_stream_index_key_blocks(0) == 0, "blocks seq=0 -> 0");
    check(hs::dsa_stream_index_key_blocks(1) == 1, "blocks seq=1 -> 1");
    check(hs::dsa_stream_index_key_blocks(65535) == 1, "blocks 65535 -> 1");
    check(hs::dsa_stream_index_key_blocks(65536) == 1, "blocks 65536 -> 1");
    check(hs::dsa_stream_index_key_blocks(65537) == 2, "blocks 65537 -> 2");
    check(hs::dsa_stream_index_key_blocks(131072) == 2, "blocks 128K -> 2");
    check(hs::dsa_stream_index_key_blocks(1048576) == 16, "blocks 1M -> 16");
    check(hs::dsa_stream_index_key_blocks(8388608) == 128, "blocks 8M -> 128");
    check(hs::dsa_stream_index_key_blocks(-5) == 0, "blocks seq<0 -> 0");
    check(hs::dsa_stream_index_key_blocks(100, 0) == 0, "blocks b_k=0 -> 0");
    check(hs::dsa_stream_index_key_blocks(100, -7) == 0, "blocks b_k<0 -> 0");
    check(hs::dsa_stream_index_key_blocks(100000, 1000) == 100, "blocks custom b_k=1000");
    check(hs::dsa_stream_index_key_blocks(8388608, 1048576) == 8, "blocks 8M/1M -> 8");
}

// ============================================================================
// resolve_dsa_idx_host_policy (NEFON_NEMOCHONK_IDX_HOST)
// ============================================================================
static void test_resolve_dsa_idx_host_policy() {
    const int M1 = 1048576, M1p1 = 1048577, M8 = 8388608;

    // nullptr / empty -> auto (>1M)
    check(!hs::resolve_dsa_idx_host_policy(M1, nullptr), "idx_host nullptr @1M -> false");
    check(hs::resolve_dsa_idx_host_policy(M1p1, nullptr), "idx_host nullptr @1M+1 -> true");
    check(hs::resolve_dsa_idx_host_policy(M8, nullptr), "idx_host nullptr @8M -> true");
    check(!hs::resolve_dsa_idx_host_policy(100, nullptr), "idx_host nullptr @100 -> false");
    check(!hs::resolve_dsa_idx_host_policy(M1, ""), "idx_host empty @1M -> false");
    check(hs::resolve_dsa_idx_host_policy(M8, ""), "idx_host empty @8M -> true");

    // "auto" (any case / whitespace) -> auto
    check(!hs::resolve_dsa_idx_host_policy(M1, "auto"), "idx_host 'auto' @1M -> false");
    check(hs::resolve_dsa_idx_host_policy(M8, "auto"), "idx_host 'auto' @8M -> true");
    check(!hs::resolve_dsa_idx_host_policy(M1, "  AUTO  "), "idx_host '  AUTO  ' @1M -> false");
    check(hs::resolve_dsa_idx_host_policy(M8, "Auto"), "idx_host 'Auto' @8M -> true");

    // explicit true overrides auto in either direction
    check(hs::resolve_dsa_idx_host_policy(M1, "1"), "idx_host '1' @1M -> true");
    check(hs::resolve_dsa_idx_host_policy(M1, "true"), "idx_host 'true' @1M -> true");
    check(hs::resolve_dsa_idx_host_policy(M1, "on"), "idx_host 'on' @1M -> true");
    check(hs::resolve_dsa_idx_host_policy(M1, "yes"), "idx_host 'yes' @1M -> true");
    check(hs::resolve_dsa_idx_host_policy(100, "on"), "idx_host 'on' @100 -> true");
    check(hs::resolve_dsa_idx_host_policy(M1, "  ON  "), "idx_host '  ON  ' @1M -> true");
    check(hs::resolve_dsa_idx_host_policy(M1, "Yes"), "idx_host 'Yes' @1M -> true");
    check(hs::resolve_dsa_idx_host_policy(M1, "TRUE"), "idx_host 'TRUE' @1M -> true");

    // explicit false overrides auto in either direction
    check(!hs::resolve_dsa_idx_host_policy(M8, "0"), "idx_host '0' @8M -> false");
    check(!hs::resolve_dsa_idx_host_policy(M8, "false"), "idx_host 'false' @8M -> false");
    check(!hs::resolve_dsa_idx_host_policy(M8, "off"), "idx_host 'off' @8M -> false");
    check(!hs::resolve_dsa_idx_host_policy(M8, "no"), "idx_host 'no' @8M -> false");
    check(!hs::resolve_dsa_idx_host_policy(M8, " FALSE "), "idx_host ' FALSE ' @8M -> false");
    check(!hs::resolve_dsa_idx_host_policy(M8, "Off"), "idx_host 'Off' @8M -> false");
    check(!hs::resolve_dsa_idx_host_policy(M1p1, "0"), "idx_host '0' @1M+1 -> false");

    // invalid strings fall back to auto
    check(!hs::resolve_dsa_idx_host_policy(M1, "banana"), "idx_host 'banana' @1M -> auto false");
    check(hs::resolve_dsa_idx_host_policy(M8, "banana"), "idx_host 'banana' @8M -> auto true");
    check(!hs::resolve_dsa_idx_host_policy(M1, "2"), "idx_host '2' @1M -> auto false");
    check(hs::resolve_dsa_idx_host_policy(M8, "maybe"), "idx_host 'maybe' @8M -> auto true");
    check(!hs::resolve_dsa_idx_host_policy(M1, "1.5"), "idx_host '1.5' @1M -> auto false");
    check(hs::resolve_dsa_idx_host_policy(M8, "ONN"), "idx_host 'ONN' @8M -> auto true");
}

// ============================================================================
// resolve_max_pos_cap
// ============================================================================
static void test_resolve_max_pos_cap() {
    const int M1 = 1048576, M4 = 4194304, M8 = 8388608;

    // opt <= cfg -> cfg (never raised)
    check(hs::resolve_max_pos_cap(1000, M1, false, false, false) == M1, "cap opt<cfg -> cfg");
    check(hs::resolve_max_pos_cap(M1, M1, false, false, false) == M1, "cap opt==cfg -> cfg");
    check(hs::resolve_max_pos_cap(-5, M1, true, true, true) == M1, "cap opt<0 -> cfg");

    // opt > cfg with no flags -> cleanly capped at cfg
    check(hs::resolve_max_pos_cap(2000000, M1, false, false, false) == M1,
          "cap opt>cfg no flags -> cfg");
    check(hs::resolve_max_pos_cap(M8, M1, false, false, false) == M1,
          "cap opt=8M no flags -> 1M");

    // NoPE / Page-BALSA-64 -> 4M tier
    check(hs::resolve_max_pos_cap(M8, M1, true, false, false) == M4, "cap nope -> 4M");
    check(hs::resolve_max_pos_cap(M8, M1, false, true, false) == M4, "cap pb64 -> 4M");
    check(hs::resolve_max_pos_cap(M8, M1, true, true, false) == M4, "cap nope+pb64 -> 4M");
    check(hs::resolve_max_pos_cap(2000000, M1, true, false, false) == M4,
          "cap opt=2M nope -> 4M tier");

    // NEFON_ALLOW_EXTRAP_CTX -> 8M tier, precedence over nope/pb64
    check(hs::resolve_max_pos_cap(M8, M1, false, false, true) == M8, "cap allow_extrap -> 8M");
    check(hs::resolve_max_pos_cap(M8, M1, true, false, true) == M8,
          "cap allow_extrap precedence over nope -> 8M");
    check(hs::resolve_max_pos_cap(M8, M1, false, true, true) == M8,
          "cap allow_extrap precedence over pb64 -> 8M");
    check(hs::resolve_max_pos_cap(M1 + 1, M1, false, false, true) == M8,
          "cap opt=1M+1 allow_extrap -> 8M tier");

    // cfg=0 -> native 1M default
    check(hs::resolve_max_pos_cap(500, 0, false, false, false) == M1, "cap cfg=0 opt<1M -> 1M");
    check(hs::resolve_max_pos_cap(2000000, 0, false, false, false) == M1,
          "cap cfg=0 opt>1M no flags -> 1M");
    check(hs::resolve_max_pos_cap(2000000, 0, true, false, false) == M4, "cap cfg=0 nope -> 4M");
    check(hs::resolve_max_pos_cap(M8, 0, false, false, true) == M8, "cap cfg=0 allow_extrap -> 8M");

    // cfg already at/above a tier -> never lowered
    check(hs::resolve_max_pos_cap(10000000, M8, true, false, false) == M8,
          "cap cfg=8M nope -> stays 8M");
    check(hs::resolve_max_pos_cap(10000000, M8, false, false, true) == M8,
          "cap cfg=8M allow_extrap -> stays 8M");
    check(hs::resolve_max_pos_cap(10000000, M4, false, true, false) == M4,
          "cap cfg=4M pb64 -> stays 4M");
}

// ============================================================================
// compute_longctx_memory_budget (hand-computed exact expectations)
// ============================================================================
static void test_compute_longctx_memory_budget() {
    const int M1 = 1048576, M8 = 8388608;

    // 1M reference: 8 DSA layers, 5 idx layers, MTP, kv_row=240, idx_row=132
    const size_t kv_layer = size_t(M1) * 240;        // 251,658,240
    const size_t idx_layer = size_t(M1) * 132;       // 138,412,032
    const size_t dsa_kv = 8 * kv_layer;              // 2,013,265,920
    const size_t mtp_kv = kv_layer;                  // 251,658,240
    const size_t total_kv = dsa_kv + mtp_kv;         // 2,264,924,160
    const size_t dsa_idx = 5 * idx_layer;            // 692,060,160
    const size_t mtp_idx = idx_layer;                // 138,412,032
    const size_t total_idx = dsa_idx + mtp_idx;      // 830,472,192

    auto b = hs::compute_longctx_memory_budget(M1, 8, 5, true, 240, 132, 132, false, false);
    check(b.max_seq_len == M1, "budget max_seq_len echoed");
    check(b.dsa_kv_bytes == dsa_kv && dsa_kv == 2013265920ULL, "budget dsa_kv exact");
    check(b.mtp_kv_bytes == mtp_kv && mtp_kv == 251658240ULL, "budget mtp_kv exact");
    check(b.total_kv_bytes == total_kv && total_kv == 2264924160ULL, "budget total_kv exact");
    check(b.dsa_idx_bytes == dsa_idx && dsa_idx == 692060160ULL, "budget dsa_idx exact");
    check(b.mtp_idx_bytes == mtp_idx && mtp_idx == 138412032ULL, "budget mtp_idx exact");
    check(b.total_idx_bytes == total_idx && total_idx == 830472192ULL, "budget total_idx exact");
    check(b.vram_bytes == total_kv + total_idx && b.vram_bytes == 3095396352ULL,
          "budget vram exact 3,095,396,352");
    check(b.host_pinned_bytes == 0, "budget host == 0 (all VRAM)");
    check(!b.overflow, "budget no overflow");
    check(b.fits_wsl2_zero_copy_cap, "budget fits WSL2 cap (host=0)");
    check(!b.kv_is_host && !b.idx_is_host, "budget host flags false");

    // idx_host=true moves total_idx to pinned host
    b = hs::compute_longctx_memory_budget(M1, 8, 5, true, 240, 132, 132, false, true);
    check(b.vram_bytes == total_kv, "budget idx_host: vram == total_kv");
    check(b.host_pinned_bytes == total_idx, "budget idx_host: host == total_idx");
    check(b.idx_is_host && !b.kv_is_host, "budget idx_host flags");
    check(b.fits_wsl2_zero_copy_cap && !b.overflow, "budget idx_host fits cap");

    // kv_host=true moves total_kv to pinned host
    b = hs::compute_longctx_memory_budget(M1, 8, 5, true, 240, 132, 132, true, false);
    check(b.vram_bytes == total_idx, "budget kv_host: vram == total_idx");
    check(b.host_pinned_bytes == total_kv, "budget kv_host: host == total_kv");
    check(b.kv_is_host && !b.idx_is_host, "budget kv_host flags");
    check(b.fits_wsl2_zero_copy_cap, "budget kv_host fits cap (2.26 GB < 6.0 GiB)");

    // both host at 1M still fits
    b = hs::compute_longctx_memory_budget(M1, 8, 5, true, 240, 132, 132, true, true);
    check(b.vram_bytes == 0, "budget both-host 1M: vram == 0");
    check(b.host_pinned_bytes == total_kv + total_idx, "budget both-host 1M: host == all");
    check(b.fits_wsl2_zero_copy_cap, "budget both-host 1M fits cap");

    // 8M with kv_host+idx_host exceeds the WSL2 zero-copy cap
    const size_t kv_layer8 = size_t(M8) * 240;       // 2,013,265,920
    const size_t idx_layer8 = size_t(M8) * 132;      // 1,107,296,256
    const size_t total_kv8 = 9 * kv_layer8;          // 18,119,393,280 (8 DSA + 1 MTP)
    const size_t total_idx8 = 6 * idx_layer8;        // 6,643,777,536 (5 idx + 1 MTP)
    b = hs::compute_longctx_memory_budget(M8, 8, 5, true, 240, 132, 132, true, true);
    check(b.total_kv_bytes == total_kv8 && total_kv8 == 18119393280ULL, "budget 8M total_kv exact");
    check(b.total_idx_bytes == total_idx8 && total_idx8 == 6643777536ULL, "budget 8M total_idx exact");
    check(b.host_pinned_bytes == total_kv8 + total_idx8 &&
          b.host_pinned_bytes == 24763170816ULL, "budget 8M host exact 24,763,170,816");
    check(b.vram_bytes == 0, "budget 8M both-host: vram == 0");
    check(!b.fits_wsl2_zero_copy_cap, "budget 8M both-host exceeds WSL2 zero-copy cap");
    check(!b.overflow, "budget 8M no arithmetic overflow");

    // 8M all-VRAM: host == 0 -> fits
    b = hs::compute_longctx_memory_budget(M8, 8, 5, true, 240, 132, 132, false, false);
    check(b.host_pinned_bytes == 0 && b.fits_wsl2_zero_copy_cap, "budget 8M all-VRAM fits");
    check(b.vram_bytes == total_kv8 + total_idx8, "budget 8M all-VRAM vram exact");

    // has_mtp=false zeroes the MTP terms
    b = hs::compute_longctx_memory_budget(M1, 8, 5, false, 240, 132, 132, false, false);
    check(b.mtp_kv_bytes == 0 && b.mtp_idx_bytes == 0, "budget no-MTP zeroes mtp terms");
    check(b.total_kv_bytes == dsa_kv && b.total_idx_bytes == dsa_idx, "budget no-MTP totals");

    // max_seq <= 0 -> zeroed budget
    b = hs::compute_longctx_memory_budget(0, 8, 5, true, 240, 132, 132, true, true);
    check(b.max_seq_len == 0 && b.dsa_kv_bytes == 0 && b.mtp_kv_bytes == 0 &&
          b.total_kv_bytes == 0 && b.dsa_idx_bytes == 0 && b.mtp_idx_bytes == 0 &&
          b.total_idx_bytes == 0 && b.vram_bytes == 0 && b.host_pinned_bytes == 0,
          "budget seq=0 fully zeroed");
    check(!b.overflow && b.fits_wsl2_zero_copy_cap, "budget seq=0 flags (no overflow, fits)");
    b = hs::compute_longctx_memory_budget(-7, 8, 5, true, 240, 132, 132, false, false);
    check(b.vram_bytes == 0 && b.host_pinned_bytes == 0 && !b.overflow, "budget seq<0 zeroed");

    // negative layer counts clamp to zero
    b = hs::compute_longctx_memory_budget(M1, -3, -2, false, 240, 132, 132, false, false);
    check(b.dsa_kv_bytes == 0 && b.dsa_idx_bytes == 0, "budget negative layers clamped to 0");
    check(b.total_kv_bytes == 0 && b.total_idx_bytes == 0 && b.vram_bytes == 0,
          "budget negative layers zero totals");

    // overflow via safe_mul (huge row bytes) -> overflow=true, bytes zeroed
    b = hs::compute_longctx_memory_budget(
        M8, 8, 5, true, std::numeric_limits<size_t>::max() / 2, 132, 132, false, false);
    check(b.overflow, "budget mul-overflow flagged");
    check(b.vram_bytes == 0 && b.host_pinned_bytes == 0, "budget mul-overflow zeroes vram/host");
    check(!b.fits_wsl2_zero_copy_cap, "budget mul-overflow does not fit cap");

    // overflow via safe_add: terms individually fit, sum does not
    // kv_layer = 2^20 * (3*2^42) = 3*2^62 (< 2^64); dsa_kv + mtp_kv = 2 * 3*2^62 > SIZE_MAX
    const size_t big_row = 3ULL << 42;
    b = hs::compute_longctx_memory_budget(M1, 1, 0, true, big_row, 132, 132, false, false);
    check(b.overflow, "budget add-overflow flagged");
    check(b.vram_bytes == 0 && b.host_pinned_bytes == 0, "budget add-overflow zeroes vram/host");
    check(!b.fits_wsl2_zero_copy_cap, "budget add-overflow does not fit cap");
}

// ============================================================================
// parse_dsa_per_head_alpha (NEFON_DSA_PER_HEAD_ALPHA)
// ============================================================================
static void test_parse_dsa_per_head_alpha() {
    const int L = 8, H = 16;
    const size_t FULL = size_t(L) * size_t(H); // 128

    // nullptr / empty / whitespace -> ok, inactive, no values (0-ULP no-op)
    auto r = hs::parse_dsa_per_head_alpha(nullptr, L, H);
    check(r.ok && !r.active && r.values.empty() && r.error.empty(),
          "alpha nullptr -> ok/inactive/empty");
    r = hs::parse_dsa_per_head_alpha("", L, H);
    check(r.ok && !r.active && r.values.empty(), "alpha '' -> ok/inactive/empty");
    r = hs::parse_dsa_per_head_alpha("   ", L, H);
    check(r.ok && !r.active && r.values.empty(), "alpha '   ' -> ok/inactive/empty");
    r = hs::parse_dsa_per_head_alpha(" \t\r\n ", L, H);
    check(r.ok && !r.active && r.values.empty(), "alpha mixed whitespace -> ok/inactive");

    // all-ones -> exact identity -> active=false (0-ULP bit-exact no-op)
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("1.0", H)).c_str(), L, H);
    check(r.ok && !r.active && r.values.empty(), "alpha 16x'1.0' -> inactive no-op");
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("1.0", FULL)).c_str(), L, H);
    check(r.ok && !r.active && r.values.empty(), "alpha 128x'1.0' -> inactive no-op");
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("1", H)).c_str(), L, H);
    check(r.ok && !r.active && r.values.empty(), "alpha 16x'1' -> inactive no-op");

    // uniform per-head CSV (n_heads values) broadcasts across layers, exact floats
    const char* toks[H] = {"0.5", "1.5", "2.5", "0.25", "4", "8", "0.125", "16",
                           "32", "64", "0.0625", "3", "5", "6", "7", "9"};
    const float expect[H] = {0.5f, 1.5f, 2.5f, 0.25f, 4.0f, 8.0f, 0.125f, 16.0f,
                             32.0f, 64.0f, 0.0625f, 3.0f, 5.0f, 6.0f, 7.0f, 9.0f};
    r = hs::parse_dsa_per_head_alpha(join_csv(std::vector<std::string>(toks, toks + H)).c_str(), L, H);
    check(r.ok && r.active, "alpha 16-value CSV -> active");
    check(r.values.size() == FULL, "alpha broadcast values.size() == layers*heads");
    if (r.values.size() == FULL) {
        bool all_exact = true;
        for (int l = 0; l < L && all_exact; ++l) {
            for (int h = 0; h < H; ++h) {
                if (r.values[size_t(l) * H + size_t(h)] != expect[h]) {
                    all_exact = false;
                    break;
                }
            }
        }
        check(all_exact, "alpha broadcast exact float values in every layer");
        check(r.values[0] == 0.5f && r.values[15] == 9.0f && r.values[16] == 0.5f &&
              r.values[FULL - 1] == 9.0f && r.values[5 * H + 9] == 64.0f,
              "alpha broadcast spot checks (layer stride + boundaries)");
    }

    // full layers*heads CSV accepted in order
    std::vector<std::string> full_toks(FULL, "1.0");
    full_toks[57] = "2.0";
    r = hs::parse_dsa_per_head_alpha(join_csv(full_toks).c_str(), L, H);
    check(r.ok && r.active && r.values.size() == FULL, "alpha full 128-value CSV accepted");
    if (r.values.size() == FULL) {
        check(r.values[57] == 2.0f && r.values[0] == 1.0f && r.values[56] == 1.0f &&
              r.values[58] == 1.0f && r.values[FULL - 1] == 1.0f,
              "alpha full CSV preserves input order");
    }

    // whitespace around tokens accepted
    {
        std::vector<std::string> ws(H, "1.0");
        ws[0] = "  0.5  ";
        ws[1] = "\t2.0 ";
        ws[2] = " 1.0";
        r = hs::parse_dsa_per_head_alpha(join_csv(ws).c_str(), L, H);
        check(r.ok && r.active && r.values.size() == FULL, "alpha whitespace tokens accepted");
        if (r.values.size() == FULL) {
            check(r.values[0] == 0.5f && r.values[1] == 2.0f && r.values[2] == 1.0f &&
                  r.values[H] == 0.5f, "alpha whitespace tokens exact after broadcast");
        }
    }

    // boundary values: min (1e-4) and max (64.0) are inclusive
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("0.0001", H)).c_str(), L, H);
    check(r.ok && r.active && r.values.size() == FULL, "alpha min boundary 1e-4 accepted");
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("64", H)).c_str(), L, H);
    check(r.ok && r.active && r.values.size() == FULL, "alpha max boundary 64 accepted");

    // rejects: invalid values
    const char* bad_values[] = {"nan", "inf", "-inf", "0", "-1", "65", "64.5",
                                "0.00001", "abc", "1.0abc", "1e999"};
    for (const char* bad : bad_values) {
        r = hs::parse_dsa_per_head_alpha(bad, L, H);
        check(!r.ok && !r.error.empty(),
              std::string("alpha rejects invalid value '") + bad + "'");
    }

    // rejects: malformed CSV structure
    const char* bad_csv[] = {"1,,1", "1,", ",1", ",", "1,,", "0.5,,2.0"};
    for (const char* bad : bad_csv) {
        r = hs::parse_dsa_per_head_alpha(bad, L, H);
        check(!r.ok, std::string("alpha rejects malformed CSV '") + bad + "'");
    }

    // rejects: wrong element counts (valid values, wrong number)
    const size_t bad_counts[] = {1, 15, 17, 32, 127, 129, 2 * FULL};
    for (size_t n : bad_counts) {
        r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("2.0", n)).c_str(), L, H);
        check(!r.ok, "alpha rejects count " + std::to_string(n) + " (need 16 or 128)");
    }
    r = hs::parse_dsa_per_head_alpha("0.5", L, H);
    check(!r.ok, "alpha rejects single '0.5' (wrong count)");

    // rejects: invalid geometry when input is non-empty
    r = hs::parse_dsa_per_head_alpha("0.5", 0, H);
    check(!r.ok, "alpha rejects num_layers=0 (non-empty input)");
    r = hs::parse_dsa_per_head_alpha("0.5", L, 0);
    check(!r.ok, "alpha rejects n_heads=0 (non-empty input)");
    r = hs::parse_dsa_per_head_alpha("0.5", -1, H);
    check(!r.ok, "alpha rejects num_layers<0 (non-empty input)");
    r = hs::parse_dsa_per_head_alpha("0.5", L, -2);
    check(!r.ok, "alpha rejects n_heads<0 (non-empty input)");

    // empty input with invalid geometry is still a clean no-op (early return)
    r = hs::parse_dsa_per_head_alpha(nullptr, 0, 0);
    check(r.ok && !r.active && r.values.empty(), "alpha nullptr + bad geometry -> no-op");
    r = hs::parse_dsa_per_head_alpha("", 0, 0);
    check(r.ok && !r.active, "alpha '' + bad geometry -> no-op");
    r = hs::parse_dsa_per_head_alpha("   ", 0, 0);
    check(r.ok && !r.active, "alpha whitespace + bad geometry -> no-op");

    // different geometry: L=2, H=8 -> per-head 8, full 16
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("2.0", 8)).c_str(), 2, 8);
    check(r.ok && r.active && r.values.size() == 16 && r.values[0] == 2.0f &&
          r.values[8] == 2.0f && r.values[15] == 2.0f, "alpha L2H8 broadcast to 16");
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("1.0", 8)).c_str(), 2, 8);
    check(r.ok && !r.active && r.values.empty(), "alpha L2H8 all-ones -> no-op");
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("3.0", 16)).c_str(), 2, 8);
    check(r.ok && r.active && r.values.size() == 16, "alpha L2H8 full-count 16 accepted");
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("2.0", 9)).c_str(), 2, 8);
    check(!r.ok, "alpha L2H8 rejects count 9");
    // L=1, H=16 -> per-head count == full count == 16
    r = hs::parse_dsa_per_head_alpha(join_csv(repeat_tok("2.0", 16)).c_str(), 1, 16);
    check(r.ok && r.active && r.values.size() == 16, "alpha L1H16 count-16 accepted");
}

// ============================================================================
// resolve_http_payload_max_bytes
// ============================================================================
static void test_resolve_http_payload_max_bytes() {
    const size_t MiB = 1024ULL * 1024ULL;
    check(hs::resolve_http_payload_max_bytes(nullptr) == 64 * MiB, "http nullptr -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("") == 64 * MiB, "http '' -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("128") == 128 * MiB, "http '128' -> 128 MiB");
    check(hs::resolve_http_payload_max_bytes("256") == 256 * MiB, "http '256' -> 256 MiB");
    check(hs::resolve_http_payload_max_bytes("1") == 64 * MiB, "http '1' -> clamp low 64 MiB");
    check(hs::resolve_http_payload_max_bytes("63") == 64 * MiB, "http '63' -> clamp low 64 MiB");
    check(hs::resolve_http_payload_max_bytes("64") == 64 * MiB, "http '64' -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("512") == 512 * MiB, "http '512' -> 512 MiB");
    check(hs::resolve_http_payload_max_bytes("513") == 512 * MiB, "http '513' -> clamp high 512 MiB");
    check(hs::resolve_http_payload_max_bytes("9999") == 512 * MiB, "http '9999' -> clamp high 512 MiB");
    check(hs::resolve_http_payload_max_bytes("abc") == 64 * MiB, "http 'abc' -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("x12") == 64 * MiB, "http 'x12' -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("0") == 64 * MiB, "http '0' -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("-5") == 64 * MiB, "http '-5' -> 64 MiB");
    check(hs::resolve_http_payload_max_bytes("99999999999999999999999") == 64 * MiB,
          "http ERANGE overflow -> 64 MiB");
}

// ============================================================================
// plan_prefix_capture_guard
// ============================================================================
static void test_plan_prefix_capture_guard() {
    // zero payload -> no capture, truncate iff disk spill disabled
    auto p = hs::plan_prefix_capture_guard(1000, 0, false);
    check(p.max_ram_blocks == 0 && p.capture_batch_blocks == 0 && p.truncate_to_ram_cap,
          "guard payload=0 spill=off -> 0/0/truncate");
    p = hs::plan_prefix_capture_guard(1000, 0, true);
    check(p.max_ram_blocks == 0 && p.capture_batch_blocks == 0 && !p.truncate_to_ram_cap,
          "guard payload=0 spill=on -> 0/0/no-truncate");

    // budget < payload -> no capture
    p = hs::plan_prefix_capture_guard(100, 200, false);
    check(p.max_ram_blocks == 0 && p.capture_batch_blocks == 0 && p.truncate_to_ram_cap,
          "guard budget<payload spill=off -> 0/0/truncate");
    p = hs::plan_prefix_capture_guard(100, 200, true);
    check(p.max_ram_blocks == 0 && p.capture_batch_blocks == 0 && !p.truncate_to_ram_cap,
          "guard budget<payload spill=on -> 0/0/no-truncate");
    p = hs::plan_prefix_capture_guard(0, 1000, false);
    check(p.max_ram_blocks == 0 && p.capture_batch_blocks == 0 && p.truncate_to_ram_cap,
          "guard budget=0 -> 0/0/truncate");

    // exact 128-block budget -> batch capped at 128
    p = hs::plan_prefix_capture_guard(128000, 1000, false);
    check(p.max_ram_blocks == 128 && p.capture_batch_blocks == 128 && p.truncate_to_ram_cap,
          "guard exact 128 blocks spill=off -> 128/128/truncate");
    p = hs::plan_prefix_capture_guard(128000, 1000, true);
    check(p.max_ram_blocks == 128 && p.capture_batch_blocks == 128 && !p.truncate_to_ram_cap,
          "guard exact 128 blocks spill=on -> 128/128/no-truncate");

    // huge budget (4 GiB / 1.5 MiB blocks) -> batch bounded at 128, >= 1
    const size_t GiB4 = 4ULL << 30;   // 4,294,967,296
    const size_t blk15 = 1572864;     // 1.5 MiB
    p = hs::plan_prefix_capture_guard(GiB4, blk15, false);
    check(p.max_ram_blocks == 2730, "guard 4GiB/1.5MiB -> max_ram_blocks == 2730");
    check(p.capture_batch_blocks == 128, "guard 4GiB/1.5MiB -> batch capped at 128");
    check(p.capture_batch_blocks >= 1, "guard batch >= 1");
    check(p.truncate_to_ram_cap, "guard 4GiB spill=off -> truncate");
    p = hs::plan_prefix_capture_guard(GiB4, blk15, true);
    check(p.max_ram_blocks == 2730 && p.capture_batch_blocks == 128 && !p.truncate_to_ram_cap,
          "guard 4GiB spill=on -> 2730/128/no-truncate");

    // small budget (30 blocks) -> batch == 30
    p = hs::plan_prefix_capture_guard(30000, 1000, false);
    check(p.max_ram_blocks == 30 && p.capture_batch_blocks == 30 && p.truncate_to_ram_cap,
          "guard 30 blocks spill=off -> 30/30/truncate");
    p = hs::plan_prefix_capture_guard(30000, 1000, true);
    check(p.max_ram_blocks == 30 && p.capture_batch_blocks == 30 && !p.truncate_to_ram_cap,
          "guard 30 blocks spill=on -> 30/30/no-truncate");

    // single-block budget
    p = hs::plan_prefix_capture_guard(1000, 1000, false);
    check(p.max_ram_blocks == 1 && p.capture_batch_blocks == 1 && p.truncate_to_ram_cap,
          "guard 1 block spill=off -> 1/1/truncate");
    p = hs::plan_prefix_capture_guard(1000, 1000, true);
    check(p.max_ram_blocks == 1 && p.capture_batch_blocks == 1 && !p.truncate_to_ram_cap,
          "guard 1 block spill=on -> 1/1/no-truncate");

    // non-multiple budget floors
    p = hs::plan_prefix_capture_guard(2500, 1000, false);
    check(p.max_ram_blocks == 2 && p.capture_batch_blocks == 2,
          "guard 2.5 blocks -> floors to 2/2");
}

// ============================================================================
// prefix_capture_block_within_cap / select_prefix_capture_blocks (Audit A1a)
// ============================================================================
static void test_select_prefix_capture_blocks() {
    // guard: 4000 B budget / 1000 B blocks = 4 blocks, disk spill OFF -> truncate on
    const auto guard_cap4 = hs::plan_prefix_capture_guard(4000, 1000, false);
    check(guard_cap4.max_ram_blocks == 4 && guard_cap4.truncate_to_ram_cap,
          "A1 guard cap4 spill=off -> 4 blocks, truncate on");
    // same budget with disk spill ON -> no truncation
    const auto guard_spill = hs::plan_prefix_capture_guard(4000, 1000, true);
    check(guard_spill.max_ram_blocks == 4 && !guard_spill.truncate_to_ram_cap,
          "A1 guard cap4 spill=on -> 4 blocks, no truncate");

    // (a) max_ram_blocks=4, candidates {0,1,2,3,4,5} -> keeps {0,1,2,3}
    const std::vector<int> cands{0, 1, 2, 3, 4, 5};
    const auto sel = hs::select_prefix_capture_blocks(cands, guard_cap4);
    check(sel == std::vector<int>({0, 1, 2, 3}), "A1 cap4 keeps chain positions {0,1,2,3}");

    // non-truncating (disk spill on) -> keeps all
    const auto sel_spill = hs::select_prefix_capture_blocks(cands, guard_spill);
    check(sel_spill == cands, "A1 spill=on keeps all candidates");

    // max_ram_blocks=0 -> none
    const auto guard_cap0 = hs::plan_prefix_capture_guard(0, 1000, false);
    check(guard_cap0.max_ram_blocks == 0 && guard_cap0.truncate_to_ram_cap,
          "A1 guard cap0 -> truncate on");
    check(hs::select_prefix_capture_blocks(cands, guard_cap0).empty(),
          "A1 cap0 selects none");

    // negative/unsorted inputs handled deterministically (input order preserved)
    const std::vector<int> messy{5, -1, 2, 0, 4, 1, 3, -7};
    check(hs::select_prefix_capture_blocks(messy, guard_cap4) == std::vector<int>({2, 0, 1, 3}),
          "A1 unsorted/negative deterministic -> {2,0,1,3}");
    check(hs::select_prefix_capture_blocks(messy, guard_spill) == messy,
          "A1 spill=on keeps unsorted/negative as-is");

    // predicate spot checks
    check(hs::prefix_capture_block_within_cap(0, guard_cap4), "A1 pred b=0 kept");
    check(hs::prefix_capture_block_within_cap(3, guard_cap4), "A1 pred b=3 kept");
    check(!hs::prefix_capture_block_within_cap(4, guard_cap4), "A1 pred b=4 dropped");
    check(!hs::prefix_capture_block_within_cap(-1, guard_cap4), "A1 pred b=-1 dropped");
    check(hs::prefix_capture_block_within_cap(4, guard_spill), "A1 pred spill=on keeps b=4");
    check(hs::prefix_capture_block_within_cap(-1, guard_spill), "A1 pred spill=on keeps b=-1");

    // empty input -> empty output
    check(hs::select_prefix_capture_blocks({}, guard_cap4).empty(),
          "A1 empty candidates -> empty");
}

// ============================================================================
// Audit A1b: full-ring stall simulation (why the position-based cut fixes it)
// ============================================================================
static void test_prefix_capture_full_ring_sim() {
    // Ring capacity 4 blocks (4000 B / 1000 B), disk spill OFF (default path:
    // truncate_to_ram_cap ON). Ring is FULL: 4 foreign blocks from other sessions
    // (none of their hashes match the new chain's hashes).
    const auto guard = hs::plan_prefix_capture_guard(4000, 1000, false);
    const size_t ring_size = 4; // == max_ram_blocks, all foreign
    check(ring_size == guard.max_ram_blocks, "A1b ring full (size == max_ram_blocks)");

    // New chat chain blocks [0..5], all missing from the ring.
    std::vector<int> chain;
    for (int b = 0; b < 6; ++b) chain.push_back(b);

    // OLD room-based cut: room = max_ram_blocks - ring_size = 0 -> need_save emptied
    // -> capture loop never runs -> evict_prefix_kv_if_needed never reached -> stall.
    const size_t old_room = (guard.max_ram_blocks > ring_size)
        ? (guard.max_ram_blocks - ring_size) : 0u;
    check(old_room == 0, "A1b old room-based cut yields room==0 (the stall)");
    std::vector<int> old_need_save = chain;
    if (old_need_save.size() > old_room) old_need_save.resize(old_room);
    check(old_need_save.empty(), "A1b old logic selects nothing -> capture stalls");

    // NEW position-based cut: keep chain positions < max_ram_blocks -> non-empty, so
    // the capture loop runs and evict_prefix_kv_if_needed LRU-evicts the foreign
    // blocks at insert time; the new chain's leading blocks get saved.
    const auto selected = hs::select_prefix_capture_blocks(chain, guard);
    check(!selected.empty(), "A1b new logic selects non-empty candidates (stall fixed)");
    check(selected == std::vector<int>({0, 1, 2, 3}),
          "A1b new logic keeps leading blocks {0,1,2,3}");
    bool all_within_cap = true;
    for (int b : selected) {
        if (b < 0 || static_cast<size_t>(b) >= guard.max_ram_blocks) all_within_cap = false;
    }
    check(all_within_cap, "A1b all selected positions < max_ram_blocks");
    // The selected leading blocks fit in the ring once foreign blocks are evicted:
    // selected.size() <= max_ram_blocks, so LRU eviction of the 4 foreign blocks
    // makes room for all of them (the insert loop evicts before each insert).
    check(selected.size() <= guard.max_ram_blocks,
          "A1b selected fit after LRU eviction of foreign blocks");

    // Partially-full ring (2 foreign of cap 4): old logic kept only room=2 blocks
    // ({0,1}); new logic keeps the full leading prefix {0,1,2,3}.
    const size_t ring_partial = 2;
    const size_t old_room2 = guard.max_ram_blocks - ring_partial;
    check(old_room2 == 2, "A1b partial ring old room == 2");
    const auto selected2 = hs::select_prefix_capture_blocks(chain, guard);
    check(selected2.size() == 4,
          "A1b partial ring new logic keeps 4 leading blocks (old kept 2)");
}

// ============================================================================
// dsa_alpha_regime_bit (Audit A2: per-head alpha graph-key regime bit)
// ============================================================================
static void test_dsa_alpha_regime_bit() {
    const int N0 = 262144; // kPerHeadAlphaDefaultN0

    // bit is 0 when alpha is off, for any length
    check(hs::dsa_alpha_regime_bit(false, 0, 1, N0) == 0, "A2 alpha bit off @past=0");
    check(hs::dsa_alpha_regime_bit(false, N0, 1, N0) == 0, "A2 alpha bit off @boundary");
    check(hs::dsa_alpha_regime_bit(false, N0 + 1, 1, N0) == 0, "A2 alpha bit off above boundary");
    check(hs::dsa_alpha_regime_bit(false, 8388608, 8, N0) == 0, "A2 alpha bit off @8M");

    // with alpha on: 0 at past_len+M <= N0, set at > N0 (boundary exact)
    check(hs::dsa_alpha_regime_bit(true, 0, 1, N0) == 0, "A2 alpha on @past=0 -> 0");
    check(hs::dsa_alpha_regime_bit(true, N0 - 1, 1, N0) == 0,
          "A2 alpha on total==N0 -> 0 (boundary 262144 exactly)");
    check(hs::dsa_alpha_regime_bit(true, N0, 1, N0) == hs::kDsaAlphaRegimeBit,
          "A2 alpha on total==N0+1 -> set (262145)");
    check(hs::dsa_alpha_regime_bit(true, N0 - 4, 4, N0) == 0, "A2 alpha on M=4 total==N0 -> 0");
    check(hs::dsa_alpha_regime_bit(true, N0 - 3, 4, N0) == hs::kDsaAlphaRegimeBit,
          "A2 alpha on M=4 total==N0+1 -> set");
    check(hs::dsa_alpha_regime_bit(true, 8388608, 1, N0) == hs::kDsaAlphaRegimeBit,
          "A2 alpha on @8M -> set");

    // M=1 keys must pass m=1 (past_len+1): same past_len, different m -> different bit
    check(hs::dsa_alpha_regime_bit(true, N0 - 1, 1, N0) == 0, "A2 m=1 below boundary -> 0");
    check(hs::dsa_alpha_regime_bit(true, N0 - 1, 2, N0) == hs::kDsaAlphaRegimeBit,
          "A2 m=2 crosses boundary -> set");

    // custom n0
    check(hs::dsa_alpha_regime_bit(true, 49, 1, 50) == 0, "A2 custom n0 boundary -> 0");
    check(hs::dsa_alpha_regime_bit(true, 50, 1, 50) == hs::kDsaAlphaRegimeBit,
          "A2 custom n0 above -> set");

    // degenerate inputs deterministic (int64 math, no overflow)
    check(hs::dsa_alpha_regime_bit(true, -5, 1, N0) == 0, "A2 negative past -> 0");
    check(hs::dsa_alpha_regime_bit(true, 0, 0, 0) == 0, "A2 total==n0==0 -> 0");
    check(hs::dsa_alpha_regime_bit(true, 1, 0, 0) == hs::kDsaAlphaRegimeBit,
          "A2 n0=0 total=1 -> set");

    // bit 21 is disjoint from every bit used by the three graph keys
    const int used_bits = 0b11 | (64 << 4) | (2 << 12) | (1 << 14) | (1 << 20);
    check((hs::kDsaAlphaRegimeBit & used_bits) == 0, "A2 bit 21 disjoint from key bits");
    check(hs::kDsaAlphaRegimeBit == (1 << 21), "A2 alpha regime bit == 1<<21");

    // key differs across the boundary only with alpha on; identical with alpha off
    const int base_key = 2 | (64 << 4) | (1 << 20); // sparse+hist11, splits=64, pb64
    const int key_below_off = base_key | hs::dsa_alpha_regime_bit(false, N0 - 1, 1, N0);
    const int key_above_off = base_key | hs::dsa_alpha_regime_bit(false, N0, 1, N0);
    check(key_below_off == key_above_off, "A2 key identical across boundary when alpha off");
    const int key_below_on = base_key | hs::dsa_alpha_regime_bit(true, N0 - 1, 1, N0);
    const int key_above_on = base_key | hs::dsa_alpha_regime_bit(true, N0, 1, N0);
    check(key_below_on != key_above_on, "A2 key differs across boundary when alpha on");
    check(key_below_on == base_key && key_above_on == (base_key | hs::kDsaAlphaRegimeBit),
          "A2 key boundary values exact (below=base, above=base|bit)");
}

// ============================================================================
// apply_layernorm_f32_host (Audit A4: host mirror of the indexer-K LayerNorm)
// ============================================================================
static bool near_f(float a, float b, float tol) {
    return std::fabs(a - b) <= tol;
}

static void test_apply_layernorm_f32_host() {
    // Hand-computed: row {1,2,3,4}, eps=0, no w/b ->
    // mean=2.5, var=1.25, inv_std=1/sqrt(1.25), y=(x-mean)*inv_std
    {
        std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
        hs::apply_layernorm_f32_host(x.data(), 1, 4, nullptr, nullptr, 0.0f);
        const float inv = 1.0f / std::sqrt(1.25f);
        check(near_f(x[0], -1.5f * inv, 1e-6f), "A4 LN y0 == -1.5/sqrt(1.25)");
        check(near_f(x[1], -0.5f * inv, 1e-6f), "A4 LN y1 == -0.5/sqrt(1.25)");
        check(near_f(x[2], 0.5f * inv, 1e-6f), "A4 LN y2 == 0.5/sqrt(1.25)");
        check(near_f(x[3], 1.5f * inv, 1e-6f), "A4 LN y3 == 1.5/sqrt(1.25)");
        // normalized row has ~zero mean and ~unit variance
        const float m = (x[0] + x[1] + x[2] + x[3]) / 4.0f;
        float v = 0.0f;
        for (float t : x) v += (t - m) * (t - m);
        v /= 4.0f;
        check(near_f(m, 0.0f, 1e-6f) && near_f(v, 1.0f, 1e-5f), "A4 LN output ~N(0,1)");
    }
    // with weight and bias: y = ((x-mean)*inv_std)*w + b (device FP32 order)
    {
        std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> w{2.0f, 2.0f, 2.0f, 2.0f};
        const std::vector<float> b{1.0f, 1.0f, 1.0f, 1.0f};
        hs::apply_layernorm_f32_host(x.data(), 1, 4, w.data(), b.data(), 0.0f);
        const float inv = 1.0f / std::sqrt(1.25f);
        check(near_f(x[0], (-1.5f * inv) * 2.0f + 1.0f, 1e-6f), "A4 LN w/b y0 exact");
        check(near_f(x[3], (1.5f * inv) * 2.0f + 1.0f, 1e-6f), "A4 LN w/b y3 exact");
    }
    // constant row: var=0 -> norm=0 -> y == b (eps>0 keeps inv_std finite, no NaN)
    {
        std::vector<float> x{5.0f, 5.0f, 5.0f, 5.0f};
        const std::vector<float> b{0.5f, 0.5f, 0.5f, 0.5f};
        hs::apply_layernorm_f32_host(x.data(), 1, 4, nullptr, b.data(), 1e-6f);
        bool ok = true;
        for (float t : x) ok = ok && near_f(t, 0.5f, 1e-5f) && std::isfinite(t);
        check(ok, "A4 LN constant row -> y == b, finite");
    }
    // multiple rows normalized independently
    {
        std::vector<float> x{1.0f, 2.0f, 3.0f, 10.0f, 20.0f, 30.0f};
        hs::apply_layernorm_f32_host(x.data(), 2, 3, nullptr, nullptr, 1e-6f);
        const float m0 = (x[0] + x[1] + x[2]) / 3.0f;
        const float m1 = (x[3] + x[4] + x[5]) / 3.0f;
        check(near_f(m0, 0.0f, 1e-6f) && near_f(m1, 0.0f, 1e-6f),
              "A4 LN rows independent (zero mean)");
    }
    // degenerate inputs are safe no-ops
    {
        hs::apply_layernorm_f32_host(nullptr, 1, 4, nullptr, nullptr, 1e-6f);
        std::vector<float> x{1.0f, 2.0f};
        hs::apply_layernorm_f32_host(x.data(), 0, 2, nullptr, nullptr, 1e-6f);
        hs::apply_layernorm_f32_host(x.data(), -1, 2, nullptr, nullptr, 1e-6f);
        hs::apply_layernorm_f32_host(x.data(), 1, 0, nullptr, nullptr, 1e-6f);
        check(x[0] == 1.0f && x[1] == 2.0f, "A4 LN degenerate inputs no-op");
    }
}

// ============================================================================
// Audit A-2.1 + B1 (Opus Window #2 P2): prefix-ring capture LRU model
// (pinned-foreign cap + root stamp)
//
// Pure model reproducing the engine's save_prefix_boundaries KV-capture rules:
//  - ring capacity in blocks (max_ram_blocks from plan_prefix_capture_guard),
//  - evict_prefix_kv_if_needed: LRU victim among non-pinned entries, with the
//    engine's all-pinned fallback (LRU overall),
//  - reverse-order touch of this call's NEW blocks (the engine's blk_entries,
//    positions [first_blk, chain.size())) before insert,
//  - position-based candidate selection (prefix_capture_block_within_cap) against
//    the A-2.1a effective cap (foreign pinned blocks subtracted),
//  - inserts in increasing chain-position order with last_use = ++clock,
//  - final reverse-order restamp mirroring stamp_chain_root_last
//    (session_parking.hpp): positions high -> low so the root is stamped LAST
//    and holds the newest last_use. B1: the engine restamps the ENTIRE chain
//    (resolve_prefix_hashes_locked 0..last_blk-1), not just the newly captured
//    blocks — modelled via ModelRootStampMode so the pre-B1 new-only behavior
//    can be contrasted in the same model.
// Audit2b B (Opus 5.6 re-audit P2): the capture tail now SPLITS the restamp by
//    ring — the KV ring keeps the whole-chain root-newest restamp above, but
//    the STATE ring is restamped for the NEW blocks (blk_entries) only, in
//    ASCENDING position order (deepest checkpoint newest; the pre-Audit1b
//    insertion-order LRU). The state ring is modelled separately below
//    (ModelStateRing + model_state_capture + test_state_ring_eviction_model),
//    where the pre-fix whole-chain root-last state order is contrasted.
// Hash ids are small ints; `resident` models ResidentMap (current-sequence hash
// per position) for the own-chain predicate resident_.matches(block_idx, hash).
// ============================================================================
struct ModelRingEntry {
    uint64_t last_use = 0;
    int block_idx = -1;
    bool pinned = false;
};

struct ModelRing {
    std::map<int, ModelRingEntry> entries; // key = block hash id
    uint64_t clock = 0;
    size_t cap_blocks = 0;
    bool disk_spill = false;
    size_t evictions = 0;
    size_t spilled = 0;

    bool present(int h) const { return entries.find(h) != entries.end(); }

    const ModelRingEntry* find_entry(int h) const {
        const auto it = entries.find(h);
        return it == entries.end() ? nullptr : &it->second;
    }

    // evict_prefix_kv_if_needed(1 block): LRU among non-pinned; all-pinned fallback.
    void evict_if_needed() {
        while (!entries.empty() && entries.size() + 1 > cap_blocks) {
            auto victim = entries.end();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (it->second.pinned) continue;
                if (victim == entries.end() || it->second.last_use < victim->second.last_use) {
                    victim = it;
                }
            }
            if (victim == entries.end()) {
                victim = entries.begin();
                for (auto it = entries.begin(); it != entries.end(); ++it) {
                    if (it->second.last_use < victim->second.last_use) victim = it;
                }
            }
            if (disk_spill) ++spilled;
            entries.erase(victim);
            ++evictions;
        }
    }

    // Insert path of save_prefix_boundaries: evict first, then insert only if it fits.
    bool insert(int h, int block_idx) {
        if (present(h)) return false;
        evict_if_needed();
        if (entries.size() + 1 > cap_blocks) return false;
        ModelRingEntry e;
        e.last_use = ++clock;
        e.block_idx = block_idx;
        entries.emplace(h, e);
        return true;
    }

    void pin(int h) {
        const auto it = entries.find(h);
        if (it != entries.end()) {
            it->second.pinned = true;
            it->second.last_use = ++clock;
        }
    }
};

struct ModelCaptureOut {
    std::vector<int> selected_positions;
    size_t pinned_foreign = 0;
    hs::PrefixCaptureGuardPlan effective_guard{};
};

// Root-restamp modes modeling the engine's save_prefix_boundaries tail:
//  - kModelNoRestamp:         pre-A-2.1b engine (no final restamp at all)
//  - kModelRestampNewOnly:    Audit1b engine, pre-B1: restamp only the newly
//                             captured positions [first_blk, chain.size())
//  - kModelRestampWholeChain: B1-fixed engine: resolve_prefix_hashes_locked over
//                             0..last_blk-1 + touch_chain_root_last_locked, i.e.
//                             restamp the ENTIRE chain root-last.
enum ModelRootStampMode {
    kModelNoRestamp = 0,
    kModelRestampNewOnly = 1,
    kModelRestampWholeChain = 2,
};

// Models one save_prefix_boundaries KV capture of `chain` (hash id per position,
// position 0 = root). Positions [0, first_blk) were captured on earlier turns;
// [first_blk, chain.size()) are the blocks newly captured by this call (the
// engine's blk_entries). pinned_cap_fix toggles the A-2.1a effective cap;
// root_stamp_mode selects the final-restamp behavior so pre-fix behavior can be
// contrasted in the same model.
static ModelCaptureOut model_capture(ModelRing& ring, const std::vector<int>& resident,
                                     const std::vector<int>& chain, bool disk_spill,
                                     bool pinned_cap_fix, ModelRootStampMode root_stamp_mode,
                                     int first_blk = 0) {
    ModelCaptureOut out;
    ring.disk_spill = disk_spill;
    const hs::PrefixCaptureGuardPlan guard =
        hs::plan_prefix_capture_guard(ring.cap_blocks, 1, disk_spill);
    const int n = static_cast<int>(chain.size());
    first_blk = std::max(0, std::min(first_blk, n));

    // Touch existing NEW blocks in reverse order (engine loop over blk_entries):
    // among this call's blocks the lower position stays newest.
    for (int idx = n - 1; idx >= first_blk; --idx) {
        const auto it = ring.entries.find(chain[size_t(idx)]);
        if (it != ring.entries.end()) {
            it->second.last_use = ++ring.clock;
            it->second.block_idx = idx;
        }
    }
    // need_save: NEW chain positions whose hash is not in the ring (the engine
    // never re-captures positions below first_blk, even if they were evicted).
    std::vector<int> need_save;
    for (int b = first_blk; b < n; ++b) {
        if (!ring.present(chain[size_t(b)])) need_save.push_back(b);
    }
    // A-2.1a: foreign pinned blocks reduce the effective cap.
    out.effective_guard = guard;
    if (pinned_cap_fix) {
        out.pinned_foreign = hs::count_pinned_foreign_prefix_blocks(
            ring.entries,
            [&](int h, int block_idx) {
                return block_idx >= 0 && size_t(block_idx) < resident.size() &&
                       resident[size_t(block_idx)] == h;
            });
        out.effective_guard =
            hs::prefix_capture_guard_with_pinned_foreign(guard, out.pinned_foreign);
    }
    // Position-based selection (engine compaction loop).
    if (guard.truncate_to_ram_cap) {
        for (int b : need_save) {
            if (hs::prefix_capture_block_within_cap(b, out.effective_guard)) {
                out.selected_positions.push_back(b);
            }
        }
    } else {
        out.selected_positions = need_save;
    }
    // Inserts in increasing position order (engine batch loop preserves order).
    for (int b : out.selected_positions) {
        ring.insert(chain[size_t(b)], b);
    }
    // Final reverse-order restamp (stamp_chain_root_last semantics), mode-dependent.
    if (root_stamp_mode == kModelRestampWholeChain) {
        // B1-fixed engine: whole chain 0..n-1, root stamped last (newest).
        for (int b = n - 1; b >= 0; --b) {
            const auto it = ring.entries.find(chain[size_t(b)]);
            if (it != ring.entries.end()) it->second.last_use = ++ring.clock;
        }
    } else if (root_stamp_mode == kModelRestampNewOnly) {
        // Audit1b engine (pre-B1): only this call's newly captured positions.
        for (int b = n - 1; b >= first_blk; --b) {
            const auto it = ring.entries.find(chain[size_t(b)]);
            if (it != ring.entries.end()) it->second.last_use = ++ring.clock;
        }
    }
    return out;
}

// ============================================================================
// Audit2b B (Opus 5.6 re-audit P2): state-ring eviction-order model
//
// Models the STATE-ring side of the engine's save_prefix_boundaries tail
// (nemochonk_engine.cu). After Audit2b B the two rings are restamped
// differently at the capture site:
//  - KV ring:    ENTIRE chain 0..last_blk-1, REVERSE order (root newest) — B1
//                (modelled above via ModelRootStampMode).
//  - State ring: NEW blocks (blk_entries, positions [first_blk, n)) only,
//                ASCENDING order (deepest checkpoint newest) — the pre-Audit1b
//                insertion-order LRU. The deepest checkpoint is the most
//                useful resume point, so it must be evicted LAST.
// ModelStateStampMode selects the state-ring restamp so the pre-fix behavior
// (3b62808: touch_chain_root_last_locked restamped BOTH rings whole-chain
// root-last, demoting the deepest checkpoint to oldest) can be contrasted.
// ============================================================================
enum ModelStateStampMode {
    kModelStateNoRestamp = 0,           // pre-Audit1b: insertion order only
    kModelStateRootLastWholeChain = 1,  // 3b62808 pre-fix: whole chain root-last (the bug)
    kModelStateNewBlocksAscending = 2,  // Audit2b B fixed: new blocks ascending
};

struct ModelStateRing {
    std::map<int, uint64_t> last_use; // key = block hash id
    uint64_t clock = 0;
    size_t cap = 0;
    size_t evictions = 0;

    bool present(int h) const { return last_use.find(h) != last_use.end(); }

    uint64_t stamp_of(int h) const {
        const auto it = last_use.find(h);
        return it == last_use.end() ? 0 : it->second;
    }

    // evict_prefix_state_if_needed(1 entry): plain LRU victim (the model uses
    // no pinned states).
    void evict_if_needed() {
        while (!last_use.empty() && last_use.size() + 1 > cap) {
            auto victim = last_use.begin();
            for (auto it = last_use.begin(); it != last_use.end(); ++it) {
                if (it->second < victim->second) victim = it;
            }
            last_use.erase(victim);
            ++evictions;
        }
    }

    // State insert path (save_prefix_state_at_slot / exact-slot path): evict
    // first, then insert only if it fits, last_use = ++clock; a re-save of an
    // existing hash refreshes its stamp.
    bool insert(int h) {
        const auto it = last_use.find(h);
        if (it != last_use.end()) {
            it->second = ++clock;
            return false;
        }
        evict_if_needed();
        if (last_use.size() + 1 > cap) return false;
        last_use.emplace(h, ++clock);
        return true;
    }
};

// Models one save_prefix_boundaries state capture of `chain` (hash id per
// position, position 0 = root). States for the newly captured positions
// [first_blk, n) are inserted in ascending position order, then the final
// restamp runs per `mode`:
//  - kModelStateRootLastWholeChain: whole chain 0..n-1 reverse (root newest,
//    deepest oldest) — the pre-Audit2b-B engine behavior.
//  - kModelStateNewBlocksAscending: only [first_blk, n) ascending (deepest
//    newest) — the Audit2b B fixed behavior.
//  - kModelStateNoRestamp: nothing (pre-Audit1b insertion order).
static void model_state_capture(ModelStateRing& ring, const std::vector<int>& chain,
                                ModelStateStampMode mode, int first_blk = 0) {
    const int n = static_cast<int>(chain.size());
    first_blk = std::max(0, std::min(first_blk, n));
    for (int b = first_blk; b < n; ++b) ring.insert(chain[size_t(b)]);
    if (mode == kModelStateRootLastWholeChain) {
        for (int b = n - 1; b >= 0; --b) {
            const auto it = ring.last_use.find(chain[size_t(b)]);
            if (it != ring.last_use.end()) it->second = ++ring.clock;
        }
    } else if (mode == kModelStateNewBlocksAscending) {
        for (int b = first_blk; b < n; ++b) {
            const auto it = ring.last_use.find(chain[size_t(b)]);
            if (it != ring.last_use.end()) it->second = ++ring.clock;
        }
    }
}

// ============================================================================
// Audit A-2.1a helpers: foreign-pinned counting + effective-cap guard
// ============================================================================
static void test_pinned_foreign_cap_helpers() {
    // count_pinned_foreign_prefix_blocks over a model ring.
    {
        ModelRing ring;
        ring.cap_blocks = 8;
        const std::vector<int> resident = {100, 101, 102, 7};
        const auto own = [&](int h, int block_idx) {
            return block_idx >= 0 && size_t(block_idx) < resident.size() &&
                   resident[size_t(block_idx)] == h;
        };
        check(hs::count_pinned_foreign_prefix_blocks(ring.entries, own) == 0,
              "A-2.1a count: empty ring -> 0");

        ring.insert(1, 0); ring.pin(1);   // foreign pinned
        ring.insert(2, 1); ring.pin(2);   // foreign pinned
        ring.insert(7, 3); ring.pin(7);   // own-chain pinned (resident[3] == 7)
        ring.insert(3, 2);                // foreign, NOT pinned
        ring.insert(4, -1); ring.pin(4);  // pinned, unknown block_idx -> conservative foreign
        check(hs::count_pinned_foreign_prefix_blocks(ring.entries, own) == 3,
              "A-2.1a count: foreign+unknown pinned counted, own-chain pinned excluded");
    }

    // prefix_capture_guard_with_pinned_foreign.
    const auto base = hs::plan_prefix_capture_guard(4000, 1000, false); // 4 blocks, truncate
    check(base.max_ram_blocks == 4 && base.truncate_to_ram_cap,
          "A-2.1a base guard 4 blocks / truncate on");
    auto g = hs::prefix_capture_guard_with_pinned_foreign(base, 0);
    check(g.max_ram_blocks == 4 && g.truncate_to_ram_cap &&
          g.capture_batch_blocks == base.capture_batch_blocks,
          "A-2.1a guard identity with 0 pinned foreign");
    g = hs::prefix_capture_guard_with_pinned_foreign(base, 2);
    check(g.max_ram_blocks == 2, "A-2.1a guard subtracts 2 pinned foreign (4->2)");
    g = hs::prefix_capture_guard_with_pinned_foreign(base, 4);
    check(g.max_ram_blocks == 0, "A-2.1a guard clamps at 0 when pinned == cap");
    g = hs::prefix_capture_guard_with_pinned_foreign(base, 7);
    check(g.max_ram_blocks == 0, "A-2.1a guard clamps at 0 when pinned > cap");

    const auto spill = hs::plan_prefix_capture_guard(4000, 1000, true); // truncate off
    g = hs::prefix_capture_guard_with_pinned_foreign(spill, 2);
    check(g.max_ram_blocks == spill.max_ram_blocks && !g.truncate_to_ram_cap,
          "A-2.1a disk-spill guard unchanged by pinned foreign");

    const auto zero = hs::plan_prefix_capture_guard(0, 1000, false);
    g = hs::prefix_capture_guard_with_pinned_foreign(zero, 3);
    check(g.max_ram_blocks == 0 && g.truncate_to_ram_cap,
          "A-2.1a zero-cap guard stays 0 with pinned foreign");
}

// ============================================================================
// Audit A-2.1a/b: LRU model scenarios (a) foreign eviction, (b) pinned cap,
// (c) root-stamp eviction order, (d) disk-spill unchanged
// ============================================================================
static void test_prefix_ring_lru_model() {
    // ---- (a) full ring of foreign blocks: new chain selected, foreign evicted ----
    {
        ModelRing ring;
        ring.cap_blocks = 4;
        for (int h = 1; h <= 4; ++h) ring.insert(h, h - 1); // foreign, stamps 1..4
        const std::vector<int> chain = {100, 101, 102, 103, 104, 105};
        const std::vector<int> resident = chain;
        const auto out = model_capture(ring, resident, chain, false, true, kModelRestampWholeChain);
        check(out.selected_positions == std::vector<int>({0, 1, 2, 3}),
              "(a) selects leading 4 of 6 chain positions");
        check(out.pinned_foreign == 0, "(a) no pinned foreign blocks");
        check(ring.present(100) && ring.present(101) && ring.present(102) && ring.present(103),
              "(a) new chain leading blocks resident (incl. root)");
        check(!ring.present(1) && !ring.present(2) && !ring.present(3) && !ring.present(4),
              "(a) all foreign blocks evicted");
        check(ring.evictions == 4, "(a) exactly 4 evictions, all foreign");
        check(!ring.present(104) && !ring.present(105),
              "(a) chain tail beyond cap not captured");
        check(ring.entries.size() == 4, "(a) ring at cap after capture");
    }

    // ---- (b) pinned foreign blocks reduce the effective cap; no self-eviction ----
    {
        ModelRing ring;
        ring.cap_blocks = 6;
        for (int h = 1; h <= 6; ++h) ring.insert(h, h - 1);
        ring.pin(1); ring.pin(2); // 2 pinned foreign + 4 evictable foreign (full)
        const std::vector<int> chain = {100, 101, 102, 103, 104, 105, 106, 107};
        const std::vector<int> resident = chain;

        // Pre-fix (cap NOT reduced): selects 6 -> inserting evicts its own root.
        ModelRing ring_bad = ring;
        const auto bad = model_capture(ring_bad, resident, chain, false, false, kModelRestampWholeChain);
        check(bad.selected_positions.size() == 6,
              "(b) pre-fix selects 6 (cap ignores pinned foreign)");
        check(!ring_bad.present(100),
              "(b) pre-fix: own root block 0 evicted by own insert (the bug)");

        // Fixed: effective cap 6-2=4 -> truncated to fit exactly, no self-eviction.
        const auto out = model_capture(ring, resident, chain, false, true, kModelRestampWholeChain);
        check(out.pinned_foreign == 2, "(b) pinned foreign counted == 2");
        check(out.effective_guard.max_ram_blocks == 4, "(b) effective cap == 6-2 == 4");
        check(out.selected_positions == std::vector<int>({0, 1, 2, 3}),
              "(b) new chain truncated to fit exactly besides pinned foreign");
        check(ring.present(100) && ring.present(101) && ring.present(102) && ring.present(103),
              "(b) all selected blocks resident incl. root (no self-eviction)");
        check(ring.present(1) && ring.present(2), "(b) pinned foreign blocks untouched");
        check(!ring.present(3) && !ring.present(4) && !ring.present(5) && !ring.present(6),
              "(b) evictable foreign blocks evicted");
        check(ring.evictions == 4, "(b) exactly 4 evictions, all foreign");
        check(ring.entries.size() == 6, "(b) ring full at cap, no overflow");
    }

    // ---- (b2) own-chain pinned blocks are NOT double-counted as foreign ----
    {
        ModelRing ring;
        ring.cap_blocks = 6;
        ring.insert(100, 0); ring.pin(100); // own-chain pinned root (position 0)
        ring.insert(1, 0); ring.pin(1);     // foreign pinned
        ring.insert(2, 1); ring.pin(2);     // foreign pinned
        for (int h = 3; h <= 5; ++h) ring.insert(h, h - 1); // foreign non-pinned (full)
        const std::vector<int> chain = {100, 101, 102, 103, 104, 105, 106, 107};
        const std::vector<int> resident = chain; // position 0 owns hash 100
        const auto out = model_capture(ring, resident, chain, false, true, kModelRestampWholeChain);
        check(out.pinned_foreign == 2,
              "(b2) own-chain pinned root excluded from foreign count");
        check(out.effective_guard.max_ram_blocks == 4, "(b2) effective cap == 6-2 == 4");
        check(out.selected_positions == std::vector<int>({1, 2, 3}),
              "(b2) positions 1..3 selected (root already resident, not double-counted)");
        check(ring.present(100) && ring.present(101) && ring.present(102) && ring.present(103),
              "(b2) chain positions 0..3 resident after capture");
        check(ring.entries.size() == 6, "(b2) ring at cap after capture");
    }

    // ---- (c) root stamped newest -> survives another chat's inserts longest ----
    {
        ModelRing ring;
        ring.cap_blocks = 4;
        const std::vector<int> chain_a = {100, 101, 102, 103};
        const std::vector<int> resident_a = chain_a;
        model_capture(ring, resident_a, chain_a, false, true, kModelRestampWholeChain);
        const auto* e0 = ring.find_entry(100);
        const auto* e1 = ring.find_entry(101);
        const auto* e2 = ring.find_entry(102);
        const auto* e3 = ring.find_entry(103);
        check(e0 && e1 && e2 && e3, "(c) chain A fully resident after capture");
        check(e0 && e1 && e2 && e3 &&
              e0->last_use > e1->last_use && e1->last_use > e2->last_use &&
              e2->last_use > e3->last_use,
              "(c) root stamped newest (last_use strictly decreasing with position)");

        // Another chat B inserts 3 blocks into the full ring: A's TAIL goes first.
        ring.insert(200, 0);
        ring.insert(201, 0);
        ring.insert(202, 0);
        check(!ring.present(103) && !ring.present(102) && !ring.present(101),
              "(c) another chat evicts A's tail blocks first");
        check(ring.present(100), "(c) root block 0 survives another chat's inserts");
        check(ring.present(200) && ring.present(201) && ring.present(202),
              "(c) chat B blocks resident");

        // Pre-fix ordering (no final restamp): root is OLDEST -> evicted first.
        ModelRing ring_bad;
        ring_bad.cap_blocks = 4;
        model_capture(ring_bad, resident_a, chain_a, false, true, kModelNoRestamp);
        const auto* b0 = ring_bad.find_entry(100);
        const auto* b3 = ring_bad.find_entry(103);
        check(b0 && b3 && b0->last_use < b3->last_use,
              "(c) pre-fix: root is oldest of its chain (the bug)");
        ring_bad.insert(200, 0);
        check(!ring_bad.present(100),
              "(c) pre-fix: another chat evicts the root first");
    }

    // ---- (d) disk-spill enabled: no truncation, path unchanged by the fix ----
    {
        ModelRing ring;
        ring.cap_blocks = 4;
        ring.disk_spill = true;
        for (int h = 1; h <= 4; ++h) ring.insert(h, h - 1);
        ring.pin(1); ring.pin(2); // 2 pinned foreign + 2 evictable foreign (full)
        const std::vector<int> chain = {100, 101, 102, 103, 104, 105, 106, 107};
        const std::vector<int> resident = chain;

        const auto out = model_capture(ring, resident, chain, true, true, kModelRestampWholeChain);
        check(!out.effective_guard.truncate_to_ram_cap,
              "(d) spill guard does not truncate");
        check(out.effective_guard.max_ram_blocks == 4,
              "(d) spill guard cap unchanged by pinned foreign");
        check(out.selected_positions.size() == 8,
              "(d) no truncation: all 8 candidates selected");
        check(out.pinned_foreign == 2, "(d) pinned foreign counted (unused on spill path)");

        // Selection identical with the A-2.1a fix disabled (spill path untouched).
        ModelRing ring2;
        ring2.cap_blocks = 4;
        ring2.disk_spill = true;
        for (int h = 1; h <= 4; ++h) ring2.insert(h, h - 1);
        ring2.pin(1); ring2.pin(2);
        const auto out2 = model_capture(ring2, resident, chain, true, false, kModelRestampWholeChain);
        check(out2.selected_positions == out.selected_positions,
              "(d) selection identical with/without pinned-cap fix on spill path");
        check(ring.spilled > 0, "(d) evictions spill to disk (modeled as persisted)");
        check(ring.present(1) && ring.present(2), "(d) pinned foreign never evicted");
    }

    // ---- (e) B1 multi-turn: turn 1 captures blocks 0..1, turn 2 captures blocks
    //     2..3 (first_blk=2), then another chat inserts. Whole-chain restamp keeps
    //     the root newest across turns so the root survives and the tail is never
    //     stranded; the pre-B1 new-only restamp lets the turn-2 tail become newer
    //     than the turn-1 root, so the other chat evicts the root first and
    //     strands the tail (the B1 bug). ----
    {
        const std::vector<int> chain_t1 = {100, 101};
        const std::vector<int> chain_t2 = {100, 101, 102, 103};
        const std::vector<int> resident_t2 = chain_t2;

        // Fixed engine (whole-chain restamp on both turns).
        ModelRing ring;
        ring.cap_blocks = 4;
        model_capture(ring, chain_t1, chain_t1, false, true, kModelRestampWholeChain, 0);
        model_capture(ring, resident_t2, chain_t2, false, true, kModelRestampWholeChain, 2);
        const auto* f0 = ring.find_entry(100);
        const auto* f1 = ring.find_entry(101);
        const auto* f2 = ring.find_entry(102);
        const auto* f3 = ring.find_entry(103);
        check(f0 && f1 && f2 && f3, "(e) fixed: chain fully resident after turn 2");
        check(f0 && f1 && f2 && f3 &&
              f0->last_use > f1->last_use && f1->last_use > f2->last_use &&
              f2->last_use > f3->last_use,
              "(e) fixed: whole-chain restamp keeps the root newest across turns");
        ring.insert(200, 0);
        ring.insert(201, 0);
        check(ring.present(100) && ring.present(101),
              "(e) fixed: root block 0 (and block 1) survive another chat's inserts");
        check(!ring.present(102) && !ring.present(103),
              "(e) fixed: tail evicted first — surviving leading prefix stays restorable");
        check(ring.present(200) && ring.present(201), "(e) fixed: chat B blocks resident");

        // Audit1b engine (pre-B1): restamp only the newly captured positions.
        ModelRing ring_bad;
        ring_bad.cap_blocks = 4;
        model_capture(ring_bad, chain_t1, chain_t1, false, true, kModelRestampNewOnly, 0);
        model_capture(ring_bad, resident_t2, chain_t2, false, true, kModelRestampNewOnly, 2);
        const auto* b0 = ring_bad.find_entry(100);
        const auto* b2 = ring_bad.find_entry(102);
        check(b0 && b2 && b2->last_use > b0->last_use,
              "(e) pre-B1: turn-2 tail is newer than the turn-1 root (the bug)");
        ring_bad.insert(200, 0);
        ring_bad.insert(201, 0);
        check(!ring_bad.present(100),
              "(e) pre-B1: another chat evicts the root before the tail");
        check(ring_bad.present(102) && ring_bad.present(103),
              "(e) pre-B1: tail stranded without its root (hash-chained, unrestorable)");
    }
}

// ============================================================================
// Audit2b B (Opus 5.6 re-audit P2): state-ring eviction order — the deepest
// checkpoint (most useful resume point) must survive; the pre-fix whole-chain
// root-last restamp evicted it first (1M prompt resumable only at ~312K with a
// 512 MiB state budget).
// ============================================================================
static void test_state_ring_eviction_model() {
    // ---- (f1) chain fits the ring: fixed order evicts the SHALLOWEST state
    //     first so the deepest checkpoint survives another chat's inserts;
    //     the pre-fix root-last order evicts the DEEPEST first (the bug). ----
    {
        const std::vector<int> chain_a = {100, 101, 102, 103};

        ModelStateRing fixed;
        fixed.cap = 4;
        model_state_capture(fixed, chain_a, kModelStateNewBlocksAscending);
        check(fixed.stamp_of(100) < fixed.stamp_of(101) &&
              fixed.stamp_of(101) < fixed.stamp_of(102) &&
              fixed.stamp_of(102) < fixed.stamp_of(103),
              "(f1) fixed: state stamps ascend with depth (deepest newest)");
        fixed.insert(200); fixed.insert(201); fixed.insert(202);
        check(!fixed.present(100) && !fixed.present(101) && !fixed.present(102),
              "(f1) fixed: another chat evicts A's shallowest checkpoints first");
        check(fixed.present(103),
              "(f1) fixed: deepest checkpoint survives (resume point kept)");

        ModelStateRing pre;
        pre.cap = 4;
        model_state_capture(pre, chain_a, kModelStateRootLastWholeChain);
        check(pre.stamp_of(100) > pre.stamp_of(101) &&
              pre.stamp_of(101) > pre.stamp_of(102) &&
              pre.stamp_of(102) > pre.stamp_of(103),
              "(f1) pre-fix: root-last restamp makes the deepest checkpoint oldest (the bug)");
        pre.insert(200); pre.insert(201); pre.insert(202);
        check(!pre.present(103) && !pre.present(102) && !pre.present(101),
              "(f1) pre-fix: another chat evicts A's deepest checkpoints first");
        check(pre.present(100),
              "(f1) pre-fix: only the shallowest (root) checkpoint survives — resume starved");
    }

    // ---- (f2) 1M-style: chain longer than the state budget (8 checkpoints,
    //     ring fits 4 — a 512 MiB budget vs a 1M prompt). The fixed order
    //     keeps the deepest checkpoints; the pre-fix root-last order starves
    //     the resume point (the 312K-of-1M analog). ----
    {
        const std::vector<int> chain = {100, 101, 102, 103, 104, 105, 106, 107};

        ModelStateRing fixed;
        fixed.cap = 4;
        model_state_capture(fixed, chain, kModelStateNewBlocksAscending);
        check(!fixed.present(100) && !fixed.present(101) &&
              !fixed.present(102) && !fixed.present(103),
              "(f2) fixed: capture evicts the shallowest checkpoints first");
        check(fixed.present(104) && fixed.present(105) &&
              fixed.present(106) && fixed.present(107),
              "(f2) fixed: 4 deepest checkpoints resident after capture");
        check(fixed.stamp_of(104) < fixed.stamp_of(105) &&
              fixed.stamp_of(105) < fixed.stamp_of(106) &&
              fixed.stamp_of(106) < fixed.stamp_of(107),
              "(f2) fixed: deepest checkpoint newest after restamp");
        fixed.insert(200); fixed.insert(201);
        int deepest_fixed = -1;
        for (int b = 0; b < 8; ++b) {
            if (fixed.present(chain[size_t(b)])) deepest_fixed = b;
        }
        check(deepest_fixed == 7,
              "(f2) fixed: deepest surviving checkpoint is block 7 (not starved)");
        check(fixed.present(107) && fixed.present(106),
              "(f2) fixed: two deepest checkpoints survive foreign inserts");

        ModelStateRing pre;
        pre.cap = 4;
        model_state_capture(pre, chain, kModelStateRootLastWholeChain);
        check(pre.present(104) && pre.present(105) &&
              pre.present(106) && pre.present(107),
              "(f2) pre-fix: same 4 deepest resident after capture");
        check(pre.stamp_of(107) < pre.stamp_of(106) &&
              pre.stamp_of(106) < pre.stamp_of(105) &&
              pre.stamp_of(105) < pre.stamp_of(104),
              "(f2) pre-fix: root-last restamp demotes the deepest to oldest (the bug)");
        pre.insert(200); pre.insert(201);
        int deepest_pre = -1;
        for (int b = 0; b < 8; ++b) {
            if (pre.present(chain[size_t(b)])) deepest_pre = b;
        }
        check(deepest_pre == 5,
              "(f2) pre-fix: deepest surviving checkpoint drops to block 5 (resume starved)");
        check(!pre.present(107) && !pre.present(106),
              "(f2) pre-fix: deepest checkpoints evicted first by foreign inserts");
    }

    // ---- (f3) multi-turn: turn 1 captures blocks 0..1, turn 2 captures
    //     blocks 2..3 (first_blk=2). Fixed restamps only the NEW blocks
    //     ascending, so the turn-2 deepest checkpoint stays newest and
    //     turn-1 checkpoints keep their older stamps; the pre-fix
    //     whole-chain root-last restamp demotes the turn-2 deepest below the
    //     turn-1 root. ----
    {
        const std::vector<int> chain_t1 = {100, 101};
        const std::vector<int> chain_t2 = {100, 101, 102, 103};

        ModelStateRing fixed;
        fixed.cap = 4;
        model_state_capture(fixed, chain_t1, kModelStateNewBlocksAscending, 0);
        model_state_capture(fixed, chain_t2, kModelStateNewBlocksAscending, 2);
        check(fixed.stamp_of(100) < fixed.stamp_of(101) &&
              fixed.stamp_of(101) < fixed.stamp_of(102) &&
              fixed.stamp_of(102) < fixed.stamp_of(103),
              "(f3) fixed: stamps ascend across turns (deepest newest)");
        fixed.insert(200); fixed.insert(201);
        check(fixed.present(103) && fixed.present(102),
              "(f3) fixed: deepest checkpoints survive foreign inserts");

        ModelStateRing pre;
        pre.cap = 4;
        model_state_capture(pre, chain_t1, kModelStateRootLastWholeChain, 0);
        model_state_capture(pre, chain_t2, kModelStateRootLastWholeChain, 2);
        check(pre.stamp_of(103) < pre.stamp_of(100),
              "(f3) pre-fix: whole-chain root-last demotes the turn-2 deepest below the root (the bug)");
        pre.insert(200); pre.insert(201);
        check(!pre.present(103),
              "(f3) pre-fix: deepest checkpoint evicted first (resume starved)");
    }

    // ---- (f4) pre-Audit1b equivalence: no restamp vs new-blocks-ascending
    //     restamp yield the same relative state order (insertion order), so
    //     the fix preserves the original state-ring LRU order. ----
    {
        const std::vector<int> chain_t1 = {100, 101};
        const std::vector<int> chain_t2 = {100, 101, 102, 103};
        ModelStateRing a, b;
        a.cap = 4; b.cap = 4;
        model_state_capture(a, chain_t1, kModelStateNoRestamp, 0);
        model_state_capture(a, chain_t2, kModelStateNoRestamp, 2);
        model_state_capture(b, chain_t1, kModelStateNewBlocksAscending, 0);
        model_state_capture(b, chain_t2, kModelStateNewBlocksAscending, 2);
        const bool same_order =
            (a.stamp_of(100) < a.stamp_of(101)) == (b.stamp_of(100) < b.stamp_of(101)) &&
            (a.stamp_of(101) < a.stamp_of(102)) == (b.stamp_of(101) < b.stamp_of(102)) &&
            (a.stamp_of(102) < a.stamp_of(103)) == (b.stamp_of(102) < b.stamp_of(103));
        check(same_order && a.stamp_of(100) < a.stamp_of(103),
              "(f4) new-blocks-ascending restamp preserves the pre-Audit1b relative order");
    }
}

// Wave-6: pure-CPU reference for DSA 0-Plateau dynamic positive-support top-K truncation.
// Mirrors dsa_dynamic_pos_topk_truncate_kernel bit-for-bit.
static void dsa_dynamic_pos_topk_truncate_ref(
    const std::vector<float>& scores_at_pos,
    std::vector<int32_t>& topk_idx,
    int32_t& topk_count,
    int seq_len,
    int topk,
    int k_min,
    bool enabled)
{
    if (!enabled) return;
    if (seq_len <= topk || topk <= 0) return;
    const int cnt = std::max(0, std::min<int>(topk_count, topk));
    const int clamped_k_min = std::clamp(k_min,
                                         hf::settings::kDsaDynamicKMinLo,
                                         hf::settings::kDsaDynamicKMinHi);
    const int k_floor = std::min(clamped_k_min, std::min(topk, seq_len));
    const int sink_end = hf::settings::kDsaDynamicSinkTokens;
    const int recent_start = std::max(0, seq_len - hf::settings::kDsaDynamicRecentWindow);

    std::vector<uint8_t> keep(static_cast<size_t>(cnt), 0);
    for (int j = 0; j < cnt; ++j) {
        const int32_t p = topk_idx[static_cast<size_t>(j)];
        if (p < 0 || p >= seq_len) {
            keep[static_cast<size_t>(j)] = 0;
        } else if (p < sink_end || p >= recent_start || scores_at_pos[static_cast<size_t>(p)] > 0.0f) {
            keep[static_cast<size_t>(j)] = 2;
        } else {
            keep[static_cast<size_t>(j)] = 1;
        }
    }

    std::vector<int32_t> out(static_cast<size_t>(topk), -1);
    int w = 0;
    for (int j = 0; j < cnt; ++j) {
        if (keep[static_cast<size_t>(j)] == 2) {
            out[static_cast<size_t>(w++)] = topk_idx[static_cast<size_t>(j)];
        }
    }
    if (w < k_floor) {
        for (int j = 0; j < cnt && w < k_floor; ++j) {
            if (keep[static_cast<size_t>(j)] == 1) {
                out[static_cast<size_t>(w++)] = topk_idx[static_cast<size_t>(j)];
            }
        }
    }
    topk_idx = std::move(out);
    topk_count = w;
}

static void test_wave6_core_v6_8m_preset() {
    constexpr int L = 8;
    constexpr int H = 16;
    constexpr int FULL = L * H;

    // Empty / whitespace stays 0-ULP no-op
    {
        auto r0 = hs::parse_dsa_per_head_alpha(
            hf::settings::expand_dsa_per_head_alpha_preset(nullptr).c_str(), L, H);
        check(r0.ok && !r0.active, "preset(nullptr) is 0-ULP no-op");
        auto r1 = hs::parse_dsa_per_head_alpha(
            hf::settings::expand_dsa_per_head_alpha_preset("   \t ").c_str(), L, H);
        check(r1.ok && !r1.active, "preset(whitespace) is 0-ULP no-op");
    }

    // Invalid preset rejects cleanly
    {
        auto r = hs::parse_dsa_per_head_alpha(
            hf::settings::expand_dsa_per_head_alpha_preset("nonexistent_preset").c_str(), L, H);
        check(!r.ok && !r.active, "unknown preset rejects cleanly");
    }

    // Case-insensitive + trimmed expansion of core_v6_8m
    for (const char* name : {"core_v6_8m", "CORE_V6_8M", "  Core_V6_8m \t"}) {
        const std::string expanded = hf::settings::expand_dsa_per_head_alpha_preset(name);
        auto r = hs::parse_dsa_per_head_alpha(expanded.c_str(), L, H);
        check(r.ok && r.active, std::string("preset(") + name + ") ok && active");
        check(static_cast<int>(r.values.size()) == FULL, "preset has 128 floats");

        int sharp = 0;
        int ones = 0;
        float max_v = 0.0f;
        for (int i = 0; i < FULL; ++i) {
            const float v = r.values[static_cast<size_t>(i)];
            if (v > 1.0f) ++sharp;
            if (v == 1.0f) ++ones;
            if (v > max_v) max_v = v;
        }
        check(sharp == 39, "core_v6_8m has exactly 39 sharp heads (> 1.0)");
        check(ones == 89, "core_v6_8m has exactly 89 heads == 1.0");
        check(std::fabs(max_v - 2.0006f) < 1e-4f, "core_v6_8m max alpha == 2.0006");
        check(std::fabs(r.values[2] - 2.0006f) < 1e-4f, "core_v6_8m L0 H2 == 2.0006");

        bool l4_all_one = true;
        for (int h = 0; h < H; ++h) {
            if (r.values[static_cast<size_t>(4 * H + h)] != 1.0f) l4_all_one = false;
        }
        check(l4_all_one, "core_v6_8m L4 all heads == 1.0");
    }
}

static void test_wave6_dynamic_pos_topk_ref() {
    constexpr int seq_len = 8192;
    constexpr int topk = 2048;

    // 1. 0-plateau query: 300 positive scores + sinks (0..3) + recent (seq_len-128..seq_len-1)
    {
        std::vector<float> scores(seq_len, 0.0f);
        std::vector<int32_t> idx;
        idx.reserve(topk);
        // Put 4 sinks, 128 recent, 300 positive mid-context tokens, and 1616 zero-score tokens
        for (int p = 0; p < 4; ++p) idx.push_back(p);
        for (int p = seq_len - 128; p < seq_len; ++p) idx.push_back(p);
        for (int i = 0; i < 300; ++i) {
            const int p = 1000 + i * 3;
            scores[static_cast<size_t>(p)] = 1.0f + float(i) * 0.01f;
            idx.push_back(p);
        }
        for (int i = 0; static_cast<int>(idx.size()) < topk; ++i) {
            idx.push_back(3000 + i); // score == 0.0f
        }
        const std::vector<int32_t> orig_idx = idx;

        // Disabled -> bit-identical no-op
        int32_t cnt_off = topk;
        dsa_dynamic_pos_topk_truncate_ref(scores, idx, cnt_off, seq_len, topk, 256, false);
        check(cnt_off == topk && idx == orig_idx, "dynamic_pos_topk=0 is bit-identical no-op");

        // Enabled -> keeps 4 + 128 + 300 = 432, skips 1616 zero-score rows
        int32_t cnt_on = topk;
        dsa_dynamic_pos_topk_truncate_ref(scores, idx, cnt_on, seq_len, topk, 256, true);
        check(cnt_on == 432, "0-plateau keeps sinks(4)+recent(128)+positive(300)==432");
        bool tail_neg1 = true;
        for (int j = cnt_on; j < topk; ++j) {
            if (idx[static_cast<size_t>(j)] != -1) tail_neg1 = false;
        }
        check(tail_neg1, "truncated tail filled with -1 sentinels");
    }

    // 2. All-positive query keeps full 2048 in exact original order
    {
        std::vector<float> scores(seq_len, 1.5f);
        std::vector<int32_t> idx(topk);
        for (int i = 0; i < topk; ++i) idx[static_cast<size_t>(i)] = 100 + i;
        const std::vector<int32_t> orig = idx;
        int32_t cnt = topk;
        dsa_dynamic_pos_topk_truncate_ref(scores, idx, cnt, seq_len, topk, 256, true);
        check(cnt == topk && idx == orig, "all-positive query preserves full 2048 in exact order");
    }

    // 3. All-zero query respects K_min=256 (sinks=4 + recent=128 + 124 padded = 256)
    {
        std::vector<float> scores(seq_len, 0.0f);
        std::vector<int32_t> idx;
        idx.reserve(topk);
        for (int i = 0; i < topk; ++i) idx.push_back(500 + i);
        idx[10] = 0; idx[11] = 1; idx[12] = 2; idx[13] = 3;
        idx[20] = seq_len - 1;
        int32_t cnt = topk;
        dsa_dynamic_pos_topk_truncate_ref(scores, idx, cnt, seq_len, topk, 256, true);
        check(cnt == 256, "all-zero query respects K_min=256");
        check(idx[0] == 0 && idx[3] == 3 && idx[4] == seq_len - 1,
              "all-zero query places sinks & recent tokens first");
        check(idx[256] == -1 && idx[topk - 1] == -1, "all-zero query sentinels beyond K_min");
    }

    // 4. Dense mode (seq_len <= topk) is a no-op
    {
        std::vector<float> scores(1024, 0.0f);
        std::vector<int32_t> idx(1024, 7);
        int32_t cnt = 1024;
        dsa_dynamic_pos_topk_truncate_ref(scores, idx, cnt, 1024, topk, 256, true);
        check(cnt == 1024 && idx[0] == 7, "dense mode (seq_len<=topk) is a no-op");
    }
}

static void test_wave6_settings_registry_dsa() {
    const auto* f_dyn = hf::settings::find_spec("NEFON_DSA_DYNAMIC_POS_TOPK");
    const auto* f_kmin = hf::settings::find_spec("NEFON_DSA_DYNAMIC_K_MIN");
    const auto* f_alpha = hf::settings::find_spec("NEFON_DSA_PER_HEAD_ALPHA");
    check(f_dyn != nullptr && std::string(f_dyn->default_value) == "0",
          "NEFON_DSA_DYNAMIC_POS_TOPK registered with default 0");
    check(f_kmin != nullptr && std::string(f_kmin->default_value) == "256" &&
              f_kmin->has_range && f_kmin->min_value == 64.0 && f_kmin->max_value == 2048.0,
          "NEFON_DSA_DYNAMIC_K_MIN registered with default 256 and range [64,2048]");
    check(f_alpha != nullptr && std::string(f_alpha->doc).find("core_v6_8m") != std::string::npos,
          "NEFON_DSA_PER_HEAD_ALPHA doc mentions core_v6_8m preset");

    // Valid NEFON_* & MEGASLOT_* spellings pass without errors
    {
        const auto rep = hf::settings::validate({
            "NEFON_DSA_DYNAMIC_POS_TOPK=1",
            "NEFON_DSA_DYNAMIC_K_MIN=384",
            "NEFON_DSA_PER_HEAD_ALPHA=core_v6_8m",
        });
        check(rep.errors.empty(), "valid NEFON_DSA_DYNAMIC_* & core_v6_8m pass validation");
    }
    {
        const auto rep = hf::settings::validate({
            "MEGASLOT_DSA_DYNAMIC_POS_TOPK=1",
            "MEGASLOT_DSA_DYNAMIC_K_MIN=512",
        });
        check(rep.errors.empty(), "valid MEGASLOT_DSA_DYNAMIC_* pass validation");
    }
    // Out-of-range K_min produces a range warning (code clamps to [64, 2048])
    {
        const auto rep_lo = hf::settings::validate({"NEFON_DSA_DYNAMIC_K_MIN=32"});
        check(!rep_lo.warnings.empty(), "NEFON_DSA_DYNAMIC_K_MIN=32 warns out-of-range");
        const auto rep_hi = hf::settings::validate({"NEFON_DSA_DYNAMIC_K_MIN=4096"});
        check(!rep_hi.warnings.empty(), "NEFON_DSA_DYNAMIC_K_MIN=4096 warns out-of-range");
    }
}

static void test_wave7e_dig_mtp_window() {
    // Settings registry check: NEFON_MTP_DIG_WINDOW default "0", range [0, 65536]
    const auto* spec = hf::settings::find_spec("NEFON_MTP_DIG_WINDOW");
    check(spec != nullptr, "NEFON_MTP_DIG_WINDOW registered");
    if (spec != nullptr) {
        check(spec->type == hf::settings::Type::Int, "NEFON_MTP_DIG_WINDOW type is int");
        check(std::string(spec->default_value) == "0", "NEFON_MTP_DIG_WINDOW default is 0");
        check(spec->has_range && spec->min_value == 0.0 && spec->max_value == 65536.0,
              "NEFON_MTP_DIG_WINDOW range is [0, 65536]");
    }
    check(hf::settings::validate({"NEFON_MTP_DIG_WINDOW=0"}).errors.empty(),
          "NEFON_MTP_DIG_WINDOW=0 valid");
    check(hf::settings::validate({"NEFON_MTP_DIG_WINDOW=2048"}).errors.empty(),
          "NEFON_MTP_DIG_WINDOW=2048 valid");
    check(hf::settings::validate({"NEFON_MTP_DIG_WINDOW=4096"}).errors.empty(),
          "NEFON_MTP_DIG_WINDOW=4096 valid");
    check(!hf::settings::validate({"NEFON_MTP_DIG_WINDOW=70000"}).warnings.empty(),
          "NEFON_MTP_DIG_WINDOW=70000 warns out-of-range");
    check(!hf::settings::validate({"NEFON_MTP_DIG_WINDOW=abc"}).errors.empty(),
          "NEFON_MTP_DIG_WINDOW=abc rejected");

    // Exact Native 1M idx_int4 VRAM savings math (9 layers = 8 trunk + 1 MTP, 72 B/row):
    //   Baseline: 9 * 1048576 * 72 = 679,477,248 B = 648.00 MiB
    //   W=2048:   8 * 1048576 * 72 + 2048 * 72 = 604,127,232 B = 576.140625 MiB (saved 71.859375 MiB)
    constexpr size_t kSeq1M = 1048576ULL;
    constexpr size_t kIdxI4RowBytes = 72ULL; // 64 B nibbles + 4 * 2 B FP16 scales
    constexpr size_t kTrunkLayers = 8ULL;
    constexpr size_t kMtpWin2048 = 2048ULL;
    constexpr double kMiB = 1024.0 * 1024.0;

    const size_t base_bytes = (kTrunkLayers + 1ULL) * kSeq1M * kIdxI4RowBytes;
    const size_t win2048_bytes = (kTrunkLayers * kSeq1M + kMtpWin2048) * kIdxI4RowBytes;
    const size_t saved2048_bytes = base_bytes - win2048_bytes;

    const double base_mib = double(base_bytes) / kMiB;
    const double win2048_mib = double(win2048_bytes) / kMiB;
    const double saved2048_mib = double(saved2048_bytes) / kMiB;

    check(base_bytes == 679477248ULL && std::fabs(base_mib - 648.0) < 1e-9,
          "DIG-MTP 1M baseline idx_int4 == 648.00 MiB (9 x 72 MiB)");
    check(win2048_bytes == 604127232ULL && std::fabs(win2048_mib - 576.140625) < 1e-9,
          "DIG-MTP 1M W=2048 idx_int4 == 576.140625 MiB");
    check(saved2048_bytes == 75350016ULL && std::fabs(saved2048_mib - 71.859375) < 1e-9,
          "DIG-MTP 1M W=2048 saved == 71.859375 MiB (71.86 MiB)");

    // W=0 / disabled or W >= max_seq yields 0 bytes saved.
    auto mtp_cap = [](int win, int max_seq) -> int {
        return (win > 0 && win < max_seq) ? win : max_seq;
    };
    check(mtp_cap(0, int(kSeq1M)) == int(kSeq1M), "DIG-MTP cap W=0 -> full max_seq");
    check(mtp_cap(int(kSeq1M), int(kSeq1M)) == int(kSeq1M), "DIG-MTP cap W==max_seq -> full max_seq");
    check(mtp_cap(2048, int(kSeq1M)) == 2048, "DIG-MTP cap W=2048 -> 2048");
    check(mtp_cap(4096, 2048) == 2048, "DIG-MTP cap W>max_seq -> max_seq");

    // Ring-index bounds safety across wrap-around boundaries (single + batch writes).
    const int cap = 2048;
    const int test_positions[] = {0, 1, 2045, 2046, 2047, 2048, 2049, 4095, 4096, 1048575};
    for (int base : test_positions) {
        const int score_pos = (base < 0) ? 0 : ((base >= cap) ? (cap - 1) : base);
        check(score_pos >= 0 && score_pos < cap, "DIG-MTP clamped score_pos in [0, cap)");
        for (int m = 0; m < 7; ++m) {
            const int write_pos = (base + m) % cap;
            check(write_pos >= 0 && write_pos < cap, "DIG-MTP ring write_pos in [0, cap)");
        }
        // Batch wrap split check for B in {1, 7, 512, 4096}
        for (int B : {1, 7, 512, 4096}) {
            const int skip = (B > cap) ? (B - cap) : 0;
            const int write_n = B - skip;
            const int dst0 = (base + skip) % cap;
            const int first_n = std::min(write_n, cap - dst0);
            const int second_n = write_n - first_n;
            check(first_n > 0 && dst0 >= 0 && dst0 + first_n <= cap,
                  "DIG-MTP batch first span strictly in [0, cap]");
            check(second_n >= 0 && second_n <= cap,
                  "DIG-MTP batch second wrap span strictly in [0, cap]");
            check(first_n + second_n == write_n && write_n <= cap,
                  "DIG-MTP batch spans cover exact retained tail");
        }
    }
    // Verify wrap example: base=2045, M=7 -> {2045,2046,2047,0,1,2,3}
    const int expect_wrap[7] = {2045, 2046, 2047, 0, 1, 2, 3};
    bool wrap_ok = true;
    for (int m = 0; m < 7; ++m) {
        if (((2045 + m) % cap) != expect_wrap[m]) wrap_ok = false;
    }
    check(wrap_ok, "DIG-MTP wrap sequence at 2045 M=7 exact");
}

// Pure C++20 reference mirror of nemochonk_remap_mtp_dig_topk_kernel (W8-4 FIX 1).
static void remap_mtp_dig_topk_ref(
    int base,
    std::vector<int32_t>& topk_idx,
    int& topk_count,
    int cap,
    int topk_cap,
    int early_stop = 0)
{
    if (early_stop != 0) return;
    if (cap <= 0 || topk_cap <= 0 || topk_idx.empty()) return;
    if (base < cap) return;
    if (cap <= topk_cap) {
        for (int i = 0; i < cap; ++i) {
            topk_idx[static_cast<size_t>(i)] = base - i;
        }
        topk_count = cap;
        return;
    }
    const int n = std::clamp(topk_count, 0, topk_cap);
    for (int i = 0; i < n; ++i) {
        const int s = topk_idx[static_cast<size_t>(i)];
        if (s < 0 || s >= cap) {
            topk_idx[static_cast<size_t>(i)] = -1;
        } else {
            int diff = (base - s) % cap;
            if (diff < 0) diff += cap;
            const int mapped = base - diff;
            topk_idx[static_cast<size_t>(i)] = (mapped >= 0 && mapped <= base) ? mapped : -1;
        }
    }
}

static void test_w8_4_dig_mtp_topk_remap() {
    constexpr int kMaxSeq = 1048576;

    // 1. W=2048, topk=2048 (W <= topk): kv_pos = W-1, W, W+1, 37245, 524288
    {
        constexpr int W = 2048;
        constexpr int kTopk = 2048;
        const int mqa_topk = std::min(kTopk, W);
        check(mqa_topk == 2048, "W8-4 DIG-MTP W=2048 mqa_topk == 2048");

        const int positions[] = {W - 1, W, W + 1, 37245, 524288};
        for (int base : positions) {
            const bool sp = (base + 1 > mqa_topk);
            std::vector<int32_t> topk(kTopk, -777);
            for (int i = 0; i < kTopk; ++i) topk[static_cast<size_t>(i)] = i;
            int count = kTopk;

            // early_stop != 0 must be a strict no-op.
            std::vector<int32_t> topk_stop = topk;
            int count_stop = 123;
            remap_mtp_dig_topk_ref(base, topk_stop, count_stop, W, kTopk, /*early_stop=*/1);
            check(topk_stop == topk && count_stop == 123,
                  "W8-4 DIG-MTP W=2048 early_stop preserves topk and count");

            // Corrupt ring-slot values before calling remap when base >= W to prove zero ring dependence.
            if (base >= W) {
                for (int i = 0; i < kTopk; ++i) topk[static_cast<size_t>(i)] = (i * 13 + 7) % W;
                count = 17;
            }
            remap_mtp_dig_topk_ref(base, topk, count, W, kTopk);

            if (base < W) {
                check(!sp, "W8-4 DIG-MTP W=2048 base=W-1 stays dense");
                check(topk[0] == 0 && topk[W - 1] == W - 1 && count == kTopk,
                      "W8-4 DIG-MTP W=2048 base<W leaves linear indices untouched");
            } else {
                check(sp, "W8-4 DIG-MTP W=2048 base>=W forces sparse MQA");
                check(count == W, "W8-4 DIG-MTP W=2048 count == W");
                bool exact = true;
                bool in_bounds = true;
                for (int i = 0; i < W; ++i) {
                    const int v = topk[static_cast<size_t>(i)];
                    if (v != base - i) exact = false;
                    if (v < (base - W + 1) || v > base || v < 0 || v >= kMaxSeq) in_bounds = false;
                }
                check(exact, "W8-4 DIG-MTP W=2048 fills exact [base-W+1, base] descending");
                check(in_bounds, "W8-4 DIG-MTP W=2048 all indices in [base-W+1, base] and < max_seq");
            }
        }
    }

    // 2. W=1024, topk=2048 (W < topk): rolling window capped by mqa_topk = W
    {
        constexpr int W = 1024;
        constexpr int kTopk = 2048;
        const int mqa_topk = std::min(kTopk, W);
        check(mqa_topk == 1024, "W8-4 DIG-MTP W=1024 mqa_topk == 1024");
        for (int base : {W - 1, W, W + 1, 37245, 524288}) {
            const bool sp = (base + 1 > mqa_topk);
            std::vector<int32_t> topk(kTopk, -999);
            int count = 0;
            remap_mtp_dig_topk_ref(base, topk, count, W, kTopk);
            if (base < W) {
                check(!sp && topk[0] == -999, "W8-4 DIG-MTP W=1024 base<W dense & untouched");
            } else {
                check(sp && count == W && topk[0] == base && topk[W - 1] == base - W + 1,
                      "W8-4 DIG-MTP W=1024 base>=W exact rolling window");
            }
        }
    }

    // 3. W=4096, topk=2048 (W > topk): kv_pos = W-1, W, W+1, 37245, 524288
    {
        constexpr int W = 4096;
        constexpr int kTopk = 2048;
        const int mqa_topk = std::min(kTopk, W);
        check(mqa_topk == 2048, "W8-4 DIG-MTP W=4096 mqa_topk == 2048");

        const int positions[] = {W - 1, W, W + 1, 37245, 524288};
        for (int base : positions) {
            const bool sp = (base + 1 > mqa_topk);
            check(sp, "W8-4 DIG-MTP W=4096 always sparse for base >= W-1");

            std::vector<int32_t> orig(kTopk);
            for (int i = 0; i < kTopk; ++i) {
                orig[static_cast<size_t>(i)] = (i * 2 + (base & 1)) % W;
            }
            // Also inject critical boundary slots: 0, 1, base%W, (base+1)%W, W-1.
            orig[0] = 0;
            orig[1] = 1;
            orig[2] = base % W;
            orig[3] = (base + 1) % W;
            orig[4] = W - 1;
            // Inject invalid ring slots to verify safe -1 sanitization (no OOB, no duplication).
            orig[kTopk - 2] = -1;
            orig[kTopk - 1] = W;

            std::vector<int32_t> topk = orig;
            int count = kTopk;
            remap_mtp_dig_topk_ref(base, topk, count, W, kTopk);

            if (base < W) {
                check(topk == orig && count == kTopk,
                      "W8-4 DIG-MTP W=4096 base=W-1 leaves indices untouched");
            } else {
                check(count == kTopk, "W8-4 DIG-MTP W=4096 preserves count");
                check(topk[2] == base, "W8-4 DIG-MTP W=4096 ring slot (base%W) maps to base");
                check(topk[3] == base - W + 1,
                      "W8-4 DIG-MTP W=4096 ring slot ((base+1)%W) maps to oldest retained base-W+1");
                check(topk[kTopk - 2] == -1 && topk[kTopk - 1] == -1,
                      "W8-4 DIG-MTP W=4096 invalid ring slots sanitize to -1");
                bool all_ok = true;
                for (int i = 0; i < kTopk - 2; ++i) {
                    const int s = orig[static_cast<size_t>(i)];
                    const int p = topk[static_cast<size_t>(i)];
                    if (p < (base - W + 1) || p > base || p < 0 || p >= kMaxSeq) all_ok = false;
                    if ((p % W) != s) all_ok = false;
                }
                check(all_ok,
                      "W8-4 DIG-MTP W=4096 every remapped ring slot satisfies p%W==s and p in [base-W+1, base]");
            }
        }
    }
}

// ============================================================================
// W9-3 (PF-7 PR-W9-1 + PR-W9-2):
//   - DIG-MTP ring-capped d_mtp_kv_cache_ (480 KiB VRAM vs 240/960/1,920 MiB)
//   - Ring-slot remap kernel parity (both W <= topk and W > topk) across
//     kv_pos = 0, W-1, W, W+1, 37245, 4194304, 8388608
//   - 4M / 8M WSL2 d3dkmthk 6.00 GiB budget guard checks
// ============================================================================
static void remap_mtp_dig_topk_ring_ref(
    int base,
    std::vector<int32_t>& topk_idx,
    int& topk_count,
    int cap,
    int topk_cap,
    bool kv_is_ring,
    int early_stop = 0)
{
    if (early_stop != 0) return;
    if (cap <= 0 || topk_cap <= 0 || topk_idx.empty()) return;
    if (base < cap) return;
    if (cap <= topk_cap) {
        for (int i = 0; i < cap; ++i) {
            if (kv_is_ring) {
                int slot = (base - i) % cap;
                if (slot < 0) slot += cap;
                topk_idx[static_cast<size_t>(i)] = slot;
            } else {
                topk_idx[static_cast<size_t>(i)] = base - i;
            }
        }
        topk_count = cap;
        return;
    }
    const int n = std::clamp(topk_count, 0, topk_cap);
    for (int i = 0; i < n; ++i) {
        const int s = topk_idx[static_cast<size_t>(i)];
        if (s < 0 || s >= cap) {
            topk_idx[static_cast<size_t>(i)] = -1;
        } else if (kv_is_ring) {
            topk_idx[static_cast<size_t>(i)] = s;
        } else {
            int diff = (base - s) % cap;
            if (diff < 0) diff += cap;
            const int mapped = base - diff;
            topk_idx[static_cast<size_t>(i)] = (mapped >= 0 && mapped <= base) ? mapped : -1;
        }
    }
}

static void test_w9_3_pf7_mtp_ring_kv_and_d3dkmthk_budget() {
    constexpr int kMaxSeq8M = hs::kExtrap8MSeqLen;
    constexpr int kMaxSeq4M = hs::kExtrap4MSeqLen;
    constexpr int kMaxSeq1M = hs::kNative1MSeqLen;
    constexpr size_t kKvRow = 240ULL;
    constexpr size_t kIdxRow = 72ULL;

    // 1. Real 6.00 GiB d3dkmthk guard catches 4M 8L K4V2 (7.50 GiB) that passed old 9.50 GiB cap!
    {
        const auto b4m_kv_only = hs::compute_longctx_memory_budget(
            kMaxSeq4M, 8, 8, /*has_mtp=*/false, kKvRow, kIdxRow, kIdxRow,
            /*kv_is_host=*/true, /*idx_is_host=*/false);
        check(b4m_kv_only.host_pinned_bytes == 8ULL * size_t(kMaxSeq4M) * kKvRow,
              "W9-3 4M 8L K4V2 host == 7,680 MiB (7.50 GiB)");
        check(!b4m_kv_only.overflow && !b4m_kv_only.fits_wsl2_zero_copy_cap,
              "W9-3 4M 8L K4V2 (7.50 GiB) rejected by 6.00 GiB d3dkmthk cap");

        const auto b4m_all = hs::compute_longctx_memory_budget(
            kMaxSeq4M, 8, 8, /*has_mtp=*/true, kKvRow, kIdxRow, kIdxRow,
            /*kv_is_host=*/true, /*idx_is_host=*/true);
        check(!b4m_all.overflow && !b4m_all.fits_wsl2_zero_copy_cap,
              "W9-3 4M 9L KV+idx all-host rejected by 6.00 GiB d3dkmthk cap");

        const auto b8m_all = hs::compute_longctx_memory_budget(
            kMaxSeq8M, 8, 8, /*has_mtp=*/true, kKvRow, kIdxRow, kIdxRow,
            /*kv_is_host=*/true, /*idx_is_host=*/true);
        check(!b8m_all.overflow && !b8m_all.fits_wsl2_zero_copy_cap,
              "W9-3 8M 9L KV+idx all-host rejected by 6.00 GiB d3dkmthk cap");

        // Exactly at 6.00 GiB boundary fits; +1 row exceeds.
        const int exact_rows_6g = static_cast<int>(hs::kWsl2ZeroCopyCapBytes / kKvRow);
        const size_t exact_bytes = static_cast<size_t>(exact_rows_6g) * kKvRow;
        check(exact_bytes <= hs::kWsl2ZeroCopyCapBytes,
              "W9-3 6.00 GiB boundary floor <= cap");
        const auto b_ok = hs::compute_longctx_memory_budget(
            exact_rows_6g, 1, 0, false, kKvRow, kIdxRow, kIdxRow, true, false);
        const auto b_over = hs::compute_longctx_memory_budget(
            exact_rows_6g + 1, 1, 0, false, kKvRow, kIdxRow, kIdxRow, true, false);
        check(b_ok.fits_wsl2_zero_copy_cap, "W9-3 exact floor of 6.00 GiB fits");
        check(!b_over.fits_wsl2_zero_copy_cap, "W9-3 floor+1 row exceeds 6.00 GiB");
    }

    // 2. Exact MTP KV ring savings: 480 KiB VRAM vs 240 MiB @ 1M, 960 MiB @ 4M, 1,920 MiB @ 8M.
    {
        constexpr int W = 2048;
        constexpr size_t kRingKvBytes = size_t(W) * kKvRow;     // 491,520 B = 480 KiB
        constexpr size_t kRingIdxBytes = size_t(W) * kIdxRow;   // 147,456 B = 144 KiB
        check(kRingKvBytes == 480ULL * 1024ULL, "W9-3 DIG-MTP ring KV == 480 KiB exact");
        check(kRingIdxBytes == 144ULL * 1024ULL, "W9-3 DIG-MTP ring idx == 144 KiB exact");

        struct Tier { int seq; const char* name; size_t lin_kv; };
        const Tier tiers[] = {
            {kMaxSeq1M, "1M", 240ULL * 1024ULL * 1024ULL},
            {kMaxSeq4M, "4M", 960ULL * 1024ULL * 1024ULL},
            {kMaxSeq8M, "8M", 1920ULL * 1024ULL * 1024ULL},
        };
        for (const auto& t : tiers) {
            const auto b_lin = hs::compute_longctx_memory_budget(
                t.seq, 8, 8, true, kKvRow, kIdxRow, kIdxRow, true, true);
            const auto b_dig = hs::compute_longctx_memory_budget_dig(
                t.seq, 8, 8, true, kKvRow, kIdxRow, kIdxRow, true, true,
                /*mtp_kv_cap=*/W, /*mtp_idx_cap=*/W, /*mtp_kv_in_vram=*/true);
            check(b_lin.mtp_kv_bytes == t.lin_kv,
                  std::string("W9-3 ") + t.name + " linear MTP KV exact");
            check(b_dig.mtp_kv_bytes == kRingKvBytes,
                  std::string("W9-3 ") + t.name + " ring MTP KV == 480 KiB");
            check(b_dig.mtp_idx_bytes == kRingIdxBytes,
                  std::string("W9-3 ") + t.name + " ring MTP idx == 144 KiB");
            check(b_dig.vram_bytes == kRingKvBytes,
                  std::string("W9-3 ") + t.name + " ring MTP KV placed in VRAM (480 KiB)");
            const size_t saved_idx = b_lin.mtp_idx_bytes - b_dig.mtp_idx_bytes;
            const size_t saved_pinned = b_lin.host_pinned_bytes - b_dig.host_pinned_bytes;
            check(saved_pinned == b_lin.mtp_kv_bytes + saved_idx,
                  std::string("W9-3 ") + t.name + " pinned savings == full linear MTP KV + idx delta");
        }
    }

    // 3. Ring-KV slot mapping for W <= topk (W=2048, topk=2048) across 0, W-1, W, W+1, 37245, 4M, 8M.
    {
        constexpr int W = 2048;
        constexpr int kTopk = 2048;
        const int positions[] = {0, W - 1, W, W + 1, 37245, kMaxSeq4M, kMaxSeq8M};
        for (int base : positions) {
            // Simulate ring buffer storing logical pos at slot (pos % W) over [max(0, base-W+1), base].
            std::vector<int32_t> ring_owner(W, -1);
            const int start_pos = std::max(0, base - W + 1);
            for (int p = start_pos; p <= base; ++p) {
                ring_owner[static_cast<size_t>(p % W)] = p;
            }
            const int mqa_past_pos = std::min(base, W - 1);
            const int seq_len = mqa_past_pos + 1;
            check(seq_len >= 1 && seq_len <= W,
                  "W9-3 ring W=2048 mqa seq_len in [1, W]");

            std::vector<int32_t> topk(kTopk, -777);
            for (int i = 0; i < kTopk; ++i) topk[static_cast<size_t>(i)] = i;
            int count = kTopk;

            // early_stop != 0 must be strict no-op
            auto topk_stop = topk;
            int count_stop = 99;
            remap_mtp_dig_topk_ring_ref(base, topk_stop, count_stop, W, kTopk, /*kv_is_ring=*/true, /*early_stop=*/1);
            check(topk_stop == topk && count_stop == 99,
                  "W9-3 ring W=2048 early_stop preserves topk and count");

            remap_mtp_dig_topk_ring_ref(base, topk, count, W, kTopk, /*kv_is_ring=*/true);
            if (base < W) {
                check(mqa_past_pos == base && topk[0] == 0 && topk[W - 1] == W - 1,
                      "W9-3 ring W=2048 base<W identity mapping");
                bool all_match = true;
                for (int s = 0; s <= base; ++s) {
                    if (ring_owner[static_cast<size_t>(s)] != s) all_match = false;
                }
                check(all_match, "W9-3 ring W=2048 base<W ring_owner[s]==s");
            } else {
                check(mqa_past_pos == W - 1 && count == W,
                      "W9-3 ring W=2048 base>=W clamped past_pos==W-1 and count==W");
                std::vector<uint8_t> seen(W, 0);
                bool all_ok = true;
                for (int i = 0; i < W; ++i) {
                    const int slot = topk[static_cast<size_t>(i)];
                    const int expected_slot = (base - i) % W;
                    if (slot != expected_slot || slot < 0 || slot >= seq_len) {
                        all_ok = false;
                        break;
                    }
                    if (ring_owner[static_cast<size_t>(slot)] != base - i) {
                        all_ok = false;
                        break;
                    }
                    if (seen[static_cast<size_t>(slot)]) {
                        all_ok = false;
                        break;
                    }
                    seen[static_cast<size_t>(slot)] = 1;
                }
                check(all_ok,
                      "W9-3 ring W=2048 base>=W exact bijection (base-i)%W -> ring_owner==base-i, 0 OOB");
            }
        }
    }

    // 4. Ring-KV slot mapping for W > topk (W=4096, topk=2048) across 0, W-1, W, W+1, 37245, 4M, 8M.
    {
        constexpr int W = 4096;
        constexpr int kTopk = 2048;
        const int positions[] = {0, W - 1, W, W + 1, 37245, kMaxSeq4M, kMaxSeq8M};
        for (int base : positions) {
            std::vector<int32_t> ring_owner(W, -1);
            const int start_pos = std::max(0, base - W + 1);
            for (int p = start_pos; p <= base; ++p) {
                ring_owner[static_cast<size_t>(p % W)] = p;
            }
            const int mqa_past_pos = std::min(base, W - 1);
            const int seq_len = mqa_past_pos + 1;

            std::vector<int32_t> orig(kTopk);
            for (int i = 0; i < kTopk; ++i) orig[static_cast<size_t>(i)] = (i * 2 + (base & 1)) % W;
            orig[0] = 0;
            orig[1] = base % W;
            orig[2] = (base + 1) % W;
            orig[3] = W - 1;
            orig[kTopk - 2] = -1;
            orig[kTopk - 1] = W;

            auto topk = orig;
            int count = kTopk;
            remap_mtp_dig_topk_ring_ref(base, topk, count, W, kTopk, /*kv_is_ring=*/true);

            if (base < W) {
                check(topk == orig && count == kTopk && mqa_past_pos == base,
                      "W9-3 ring W=4096 base<W untouched and past_pos==base");
            } else {
                check(mqa_past_pos == W - 1 && seq_len == W && count == kTopk,
                      "W9-3 ring W=4096 base>=W clamped seq_len==W and count preserved");
                check(topk[1] == (base % W) && ring_owner[static_cast<size_t>(topk[1])] == base,
                      "W9-3 ring W=4096 newest slot maps to base");
                check(topk[2] == ((base + 1) % W) &&
                          ring_owner[static_cast<size_t>(topk[2])] == (base - W + 1),
                      "W9-3 ring W=4096 oldest slot maps to base-W+1");
                check(topk[kTopk - 2] == -1 && topk[kTopk - 1] == -1,
                      "W9-3 ring W=4096 invalid slots sanitized to -1");
                bool all_ok = true;
                for (int i = 0; i < kTopk - 2; ++i) {
                    const int s = topk[static_cast<size_t>(i)];
                    if (s != orig[static_cast<size_t>(i)] || s < 0 || s >= seq_len) all_ok = false;
                    else {
                        const int owner = ring_owner[static_cast<size_t>(s)];
                        if (owner < (base - W + 1) || owner > base) all_ok = false;
                    }
                }
                check(all_ok,
                      "W9-3 ring W=4096 valid ring slots preserved directly and own [base-W+1, base], 0 OOB");
            }
        }
    }

    // 5. populate_mtp_kv_batch wraparound split logic (kv_pos + B crossing W and B > W).
    {
        constexpr int W = 2048;
        auto check_batch = [&](int kv_pos, int B) {
            std::vector<int> written(W, -1);
            const int skip = std::max(0, B - W);
            const int write_n = B - skip;
            const int dst0 = (kv_pos + skip) % W;
            const int first_n = std::min(write_n, W - dst0);
            const int second_n = write_n - first_n;
            check(dst0 >= 0 && dst0 + first_n <= W && second_n >= 0 && second_n <= W,
                  "W9-3 batch wrap split strictly within [0, W]");
            for (int i = 0; i < first_n; ++i) written[static_cast<size_t>(dst0 + i)] = kv_pos + skip + i;
            for (int i = 0; i < second_n; ++i) written[static_cast<size_t>(i)] = kv_pos + skip + first_n + i;
            bool ok = true;
            for (int logical = kv_pos + skip; logical < kv_pos + B; ++logical) {
                if (written[static_cast<size_t>(logical % W)] != logical) ok = false;
            }
            check(ok, "W9-3 batch wrap split exact for all surviving rows");
        };
        check_batch(0, 1);
        check_batch(W - 1, 1);
        check_batch(W - 10, 64);
        check_batch(kMaxSeq4M - 32, 64);
        check_batch(kMaxSeq8M - 16, 16);
        check_batch(37245, W + 137);
    }
}

int main() {
    test_constants();
    test_safe_arith();
    test_addressing();
    test_dsa_split_kv_range();
    test_stream_index_key_blocks();
    test_resolve_dsa_idx_host_policy();
    test_resolve_max_pos_cap();
    test_compute_longctx_memory_budget();
    test_parse_dsa_per_head_alpha();
    test_resolve_http_payload_max_bytes();
    test_plan_prefix_capture_guard();
    test_select_prefix_capture_blocks();
    test_prefix_capture_full_ring_sim();
    test_pinned_foreign_cap_helpers();
    test_prefix_ring_lru_model();
    test_state_ring_eviction_model();
    test_dsa_alpha_regime_bit();
    test_apply_layernorm_f32_host();
    test_wave6_core_v6_8m_preset();
    test_wave6_dynamic_pos_topk_ref();
    test_wave6_settings_registry_dsa();
    test_wave7e_dig_mtp_window();
    test_w8_4_dig_mtp_topk_remap();
    test_w9_3_pf7_mtp_ring_kv_and_d3dkmthk_budget();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
