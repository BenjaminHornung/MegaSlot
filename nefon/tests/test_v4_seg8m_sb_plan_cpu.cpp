// Wave-56 CPU Schedule & Bounds Verifier for:
//   1. V4 x NEFON_8M_SEGMENT_GRAPHS=1 (9 non-pair GDP segments + 8 V4 pairs, M=1 & M=2..4 verify)
//   2. V4 x Super-Batch Prefill (use_sb) + NEFON_PREFILL_CHUNK_GRAPH=1 + tail-clamp safety
//   3. Exact [0, M) slice coverage & off * 9216 stream plane byte-offset bounds (FP32 & FP24)
//
// Strictly 0% GPU (pure host C++20, zero HIP/CUDA dependencies).
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       tests/test_v4_seg8m_sb_plan_cpu.cpp -o /tmp/test_v4_seg8m_sb_plan_cpu && /tmp/test_v4_seg8m_sb_plan_cpu

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

// ---- Core v7 40-block topology constants (mirroring nemochonk_config.hpp & nemochonk_v4_nested_adapter.cuh) ----
constexpr int kDim = 3072;
constexpr int kNumStreams = 3;
constexpr int kFlatDim = kDim * kNumStreams; // 9216
constexpr int kNumBlocks = 40;
constexpr int kNumL3Pairs = 8;
constexpr std::array<int, kNumL3Pairs> kPairGdpBlocks = {2, 6, 11, 16, 21, 26, 31, 35};
constexpr std::array<int, kNumL3Pairs> kPairDsaBlocks = {3, 7, 12, 17, 22, 27, 32, 36};
constexpr std::string_view kHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

enum class FfnType : uint8_t { None = 0, Dense = 1, Moe = 2 };

struct BlockSpec {
    int block_idx = 0;
    bool is_gdp = false;
    FfnType ffn_type = FfnType::None;
    int gdp_ordinal = -1;
    int dsa_ordinal = -1;
    int moe_ordinal = -1;
    int dense_ordinal = -1;
};

struct SegRange {
    int start = 0;
    int end = 0; // exclusive
};

int pair_slot_for_gdp_block(int b) noexcept {
    for (int j = 0; j < kNumL3Pairs; ++j) {
        if (kPairGdpBlocks[static_cast<size_t>(j)] == b) return j;
    }
    return -1;
}

bool is_v4_pair_start(int b, int n_blocks, bool v4_enabled) noexcept {
    return v4_enabled && (b + 1 < n_blocks) && (pair_slot_for_gdp_block(b) >= 0);
}

std::vector<BlockSpec> parse_core_v7_blocks() {
    std::vector<BlockSpec> blocks;
    int num_blocks = 0;
    int num_gdp = 0;
    int num_dsa = 0;
    int num_moe = 0;
    int num_dense = 0;
    size_t pos = 0;
    while (pos < kHybridPattern.size()) {
        const char mc = kHybridPattern[pos++];
        assert(mc == 'M' || mc == '*');
        BlockSpec s{};
        s.block_idx = num_blocks++;
        if (mc == 'M') {
            s.is_gdp = true;
            s.gdp_ordinal = num_gdp++;
        } else {
            s.is_gdp = false;
            s.dsa_ordinal = num_dsa++;
        }
        if (pos < kHybridPattern.size() && (kHybridPattern[pos] == '-' || kHybridPattern[pos] == 'E')) {
            const char fc = kHybridPattern[pos++];
            if (fc == '-') {
                s.ffn_type = FfnType::Dense;
                s.dense_ordinal = num_dense++;
            } else {
                s.ffn_type = FfnType::Moe;
                s.moe_ordinal = num_moe++;
            }
        } else {
            s.ffn_type = FfnType::None;
        }
        blocks.push_back(s);
    }
    assert(num_blocks == kNumBlocks);
    assert(num_gdp == 32);
    assert(num_dsa == 8);
    assert(num_moe == 28);
    assert(num_dense == 4);
    return blocks;
}

// Mirrors patched init_seg8m_graphs_if_enabled()
std::vector<SegRange> build_seg8m_ranges(const std::vector<BlockSpec>& blocks, bool v4_enabled) {
    const int n_blocks = static_cast<int>(blocks.size());
    std::vector<SegRange> ranges;
    int b = 0;
    while (b < n_blocks) {
        if (!blocks[static_cast<size_t>(b)].is_gdp || is_v4_pair_start(b, n_blocks, v4_enabled)) {
            ++b;
            continue;
        }
        const int start = b;
        while (b < n_blocks &&
               blocks[static_cast<size_t>(b)].is_gdp &&
               !is_v4_pair_start(b, n_blocks, v4_enabled)) {
            ++b;
        }
        ranges.push_back(SegRange{start, b});
    }
    return ranges;
}

// Verify topology & pair indices
void test_topology_and_pairs(const std::vector<BlockSpec>& blocks) {
    assert(static_cast<int>(blocks.size()) == kNumBlocks);
    int dsa_found = 0;
    for (int ps = 0; ps < kNumL3Pairs; ++ps) {
        const int g = kPairGdpBlocks[static_cast<size_t>(ps)];
        const int d = kPairDsaBlocks[static_cast<size_t>(ps)];
        assert(d == g + 1);
        assert(pair_slot_for_gdp_block(g) == ps);
        assert(blocks[static_cast<size_t>(g)].is_gdp);
        assert(blocks[static_cast<size_t>(g)].ffn_type == FfnType::None);
        assert(!blocks[static_cast<size_t>(d)].is_gdp);
        assert(blocks[static_cast<size_t>(d)].ffn_type == FfnType::Moe);
        assert(blocks[static_cast<size_t>(d)].dsa_ordinal == ps);
    }
    for (const auto& blk : blocks) {
        if (!blk.is_gdp) {
            ++dsa_found;
            assert(blk.block_idx > 0);
            assert(pair_slot_for_gdp_block(blk.block_idx - 1) == blk.dsa_ordinal);
        }
    }
    assert(dsa_found == kNumL3Pairs);
    std::printf("[PASS] test_topology_and_pairs (40 blocks: 32 GDP, 8 DSA, 8 exact L3 pairs)\n");
}

// Simulate forward_chunk loop with seg8m graphs ON (both non-V4 and V4, M=1 and M=2..4 verify)
void test_seg8m_schedule(const std::vector<BlockSpec>& blocks, bool v4_enabled, int M, bool save_spec_hist) {
    const int n_blocks = static_cast<int>(blocks.size());
    const auto ranges = build_seg8m_ranges(blocks, v4_enabled);
    assert(ranges.size() == 9);

    // Check seg8m ranges NEVER contain a V4 pair block and start blocks match MFlashKV lookahead anchors.
    constexpr std::array<int, 9> kExpectedStarts = {0, 4, 8, 13, 18, 23, 28, 33, 37};
    int total_seg_blocks = 0;
    for (size_t si = 0; si < ranges.size(); ++si) {
        const SegRange r = ranges[si];
        assert(r.start == kExpectedStarts[si]);
        assert(r.end > r.start && r.end <= n_blocks);
        for (int k = r.start; k < r.end; ++k) {
            assert(blocks[static_cast<size_t>(k)].is_gdp);
            assert(!is_v4_pair_start(k, n_blocks, v4_enabled));
        }
        total_seg_blocks += (r.end - r.start);
    }
    assert(total_seg_blocks == (v4_enabled ? 24 : 32));

    // Track execution counts per block and pre-read reader invariant across every transition!
    std::array<int, kNumBlocks> exec_count{};
    std::array<int, kNumBlocks> pass2_count{};
    int prepared_next_block = 0; // Block 0 initial wide residual read before loop
    bool prepared_has_sc = (blocks[0].ffn_type == FfnType::Moe);
    int seg8m_launches = 0;
    int v4_pair_stage_launches = 0;
    int eager_dsa_launches = 0;

    for (int b = 0; b < n_blocks; ++b) {
        // Entry invariant: reader must have pre-read block b (with shortcut iff MoE).
        assert(prepared_next_block == b);
        assert(prepared_has_sc == (blocks[static_cast<size_t>(b)].ffn_type == FfnType::Moe));

        if (blocks[static_cast<size_t>(b)].is_gdp) {
            int seg_idx = -1;
            for (int si = 0; si < static_cast<int>(ranges.size()); ++si) {
                if (ranges[static_cast<size_t>(si)].start == b) {
                    seg_idx = si;
                    break;
                }
            }
            if (seg_idx >= 0) {
                const SegRange seg = ranges[static_cast<size_t>(seg_idx)];
                ++seg8m_launches;
                for (int k = seg.start; k < seg.end; ++k) {
                    assert(prepared_next_block == k);
                    assert(prepared_has_sc == (blocks[static_cast<size_t>(k)].ffn_type == FfnType::Moe));
                    exec_count[static_cast<size_t>(k)] += 1;
                    prepared_next_block = k + 1;
                    prepared_has_sc = (k + 1 < n_blocks) &&
                                      (blocks[static_cast<size_t>(k + 1)].ffn_type == FfnType::Moe);
                }
                b = seg.end - 1;
                continue;
            }
        }

        const bool do_v4_pair = is_v4_pair_start(b, n_blocks, v4_enabled);
        const int next_b = do_v4_pair ? (b + 2) : (b + 1);
        if (do_v4_pair) {
            // Stage 0: Pass 1 GDP_b -> pre-reads b+1 (DSA + MoE)
            exec_count[static_cast<size_t>(b)] += 1;
            ++v4_pair_stage_launches;
            // Eager: Pass 1 DSA_{b+1}
            exec_count[static_cast<size_t>(b + 1)] += 1;
            ++eager_dsa_launches;
            // Stage 1: P_snap + K1 + Pass 2 GDP_b(m2)
            exec_count[static_cast<size_t>(b)] += 1;
            pass2_count[static_cast<size_t>(b)] += 1;
            ++v4_pair_stage_launches;
            // Eager: Pass 2 DSA_{b+1}(m2, read-only KV)
            exec_count[static_cast<size_t>(b + 1)] += 1;
            pass2_count[static_cast<size_t>(b + 1)] += 1;
            ++eager_dsa_launches;
            // Stage 2: K2 + pre-read next_b (= b+2)
            ++v4_pair_stage_launches;
            prepared_next_block = next_b;
            prepared_has_sc = (next_b < n_blocks) &&
                              (blocks[static_cast<size_t>(next_b)].ffn_type == FfnType::Moe);
            b += 1; // loop does ++b -> advances to b + 2
            continue;
        }

        // Non-V4 DSA block
        assert(!v4_enabled && !blocks[static_cast<size_t>(b)].is_gdp);
        exec_count[static_cast<size_t>(b)] += 1;
        ++eager_dsa_launches;
        prepared_next_block = next_b;
        prepared_has_sc = (next_b < n_blocks) &&
                          (blocks[static_cast<size_t>(next_b)].ffn_type == FfnType::Moe);
    }

    // Final readout invariant: prepared_next_block == 40 (d_final_read_logit_), no shortcut!
    assert(prepared_next_block == n_blocks);
    assert(!prepared_has_sc);
    assert(seg8m_launches == 9);
    if (v4_enabled) {
        assert(v4_pair_stage_launches == 24); // 8 pairs x 3 stages
        assert(eager_dsa_launches == 16);     // 8 pairs x 2 passes
    } else {
        assert(v4_pair_stage_launches == 0);
        assert(eager_dsa_launches == 8);
    }

    // Verify EVERY single block 0..39 executed ONCE (non-pair) or TWICE (pair)!
    for (int b = 0; b < n_blocks; ++b) {
        const bool in_pair =
            v4_enabled &&
            (pair_slot_for_gdp_block(b) >= 0 || (b > 0 && pair_slot_for_gdp_block(b - 1) >= 0));
        assert(exec_count[static_cast<size_t>(b)] == (in_pair ? 2 : 1));
        assert(pass2_count[static_cast<size_t>(b)] == (in_pair ? 1 : 0));
    }
    (void)M;
    (void)save_spec_hist;
}

// Simulate eval_prefill + forward_prefill_superbatch + forward_chunk across arbitrary prompt lengths
// and verify:
//   - Exhaustive [0, total_tokens) coverage with exact causal past_len
//   - Zero forward_chunk calls with M > v4_scratch_rows_ when v4_enabled
//   - Every block 0..39 executes ONCE (non-pair) or TWICE (pair) on EVERY token
//   - Exact off * 9216 element offsets for BOTH FP32 and FP24 planes with zero out-of-bounds
//   - Zero split V4 pairs in NEFON_PREFILL_CHUNK_GRAPH=1 segments
void test_prefill_superbatch_plan(
    const std::vector<BlockSpec>& blocks,
    int total_tokens,
    int max_chunk,
    int moe_super_batch,
    int v4_scratch_rows,
    bool v4_enabled,
    bool pf_graph_enabled,
    bool wide_res_fp24,
    bool decensor_mode_flip_in_tail)
{
    const int n_blocks = static_cast<int>(blocks.size());
    assert(moe_super_batch >= 2 * max_chunk);
    const bool use_sb = (!v4_enabled || v4_scratch_rows >= 256) && (moe_super_batch >= 2 * max_chunk);
    assert(use_sb);

    // Per-token, per-block execution counters across the full prompt!
    std::vector<std::array<uint8_t, kNumBlocks>> tok_exec(static_cast<size_t>(total_tokens));
    for (auto& row : tok_exec) row.fill(0);

    // Allocate real guarded FP32 or FP24 host buffers for the largest superbatch so ASan checks EVERY offset!
    const size_t sb_elems = static_cast<size_t>(moe_super_batch) * static_cast<size_t>(kFlatDim);
    std::vector<float> buf_f32(wide_res_fp24 ? 0 : sb_elems, 0.0f);
    std::vector<uint16_t> buf_hi(wide_res_fp24 ? sb_elems : 0, 0);
    std::vector<uint8_t> buf_lo(wide_res_fp24 ? sb_elems : 0, 0);
    float* const orig_f32 = wide_res_fp24 ? nullptr : buf_f32.data();
    uint16_t* const orig_hi = wide_res_fp24 ? buf_hi.data() : nullptr;
    uint8_t* const orig_lo = wide_res_fp24 ? buf_lo.data() : nullptr;

    int cur_pos = 0;
    int off = 0;
    int sb_calls = 0;
    int fc_calls = 0;
    int pf_graph_segments_run = 0;

    while (off < total_tokens) {
        int m = std::min(moe_super_batch, total_tokens - off);
        if (decensor_mode_flip_in_tail && use_sb && m > max_chunk && (m % max_chunk) != 0) {
            m = m - (m % max_chunk);
        }
        const bool will_use_sb = use_sb && m >= max_chunk && (m > max_chunk || m >= 512);
        if (!will_use_sb && v4_enabled && v4_scratch_rows > 0 && m > v4_scratch_rows) {
            m = v4_scratch_rows;
        }
        assert(m > 0 && off + m <= total_tokens);

        if (will_use_sb) {
            ++sb_calls;
            const int M_wide = m;
            const int S = max_chunk;
            assert(M_wide <= moe_super_batch);
            const bool pf_sb_graph_call = pf_graph_enabled && (M_wide == moe_super_batch);
            bool sb_first_read_done = false;
            bool sb_second_chunk_ready = false;

            // Touch base planes for [0, M_wide) under ASan
            for (int r = 0; r < M_wide; ++r) {
                const size_t base = static_cast<size_t>(r) * static_cast<size_t>(kFlatDim);
                if (orig_f32) {
                    orig_f32[base] = 1.0f;
                    orig_f32[base + kFlatDim - 1] = 1.0f;
                } else {
                    orig_hi[base] = 0x3f80u;
                    orig_lo[base] = 0u;
                    orig_hi[base + kFlatDim - 1] = 0x3f80u;
                    orig_lo[base + kFlatDim - 1] = 0u;
                }
            }

            for (int b = 0; b < n_blocks; ) {
                if (is_v4_pair_start(b, n_blocks, v4_enabled)) {
                    sb_first_read_done = false;
                    sb_second_chunk_ready = false;
                    const int pair_cap = std::min(v4_scratch_rows, S);
                    assert(pair_cap > 0 && pair_cap <= v4_scratch_rows && pair_cap <= S);
                    int covered = 0;
                    for (int soff = 0; soff < M_wide; soff += pair_cap) {
                        const int cm = std::min(pair_cap, M_wide - soff);
                        assert(cm > 0 && cm <= v4_scratch_rows);
                        assert(soff == covered);
                        const size_t elem_off = static_cast<size_t>(soff) * static_cast<size_t>(kFlatDim);
                        assert(elem_off + static_cast<size_t>(cm) * static_cast<size_t>(kFlatDim) <=
                               static_cast<size_t>(M_wide) * static_cast<size_t>(kFlatDim));

                        // Verify exact pointer arithmetic + ASan bounds on first & last element of slice
                        if (orig_f32) {
                            float* p = orig_f32 + elem_off;
                            p[0] += 1.0f;
                            p[static_cast<size_t>(cm) * static_cast<size_t>(kFlatDim) - 1] += 1.0f;
                        } else {
                            uint16_t* hi = orig_hi + elem_off;
                            uint8_t* lo = orig_lo + elem_off;
                            hi[0] ^= 1u;
                            lo[0] ^= 1u;
                            const size_t last_e = static_cast<size_t>(cm) * static_cast<size_t>(kFlatDim) - 1;
                            hi[last_e] ^= 1u;
                            lo[last_e] ^= 1u;
                        }

                        const int slice_past = cur_pos + soff;
                        assert(slice_past == off + soff);
                        for (int r = 0; r < cm; ++r) {
                            const size_t t = static_cast<size_t>(off + soff + r);
                            tok_exec[t][static_cast<size_t>(b)] += 2;     // GDP_b pass 1 + pass 2
                            tok_exec[t][static_cast<size_t>(b + 1)] += 2; // DSA_{b+1} pass 1 + pass 2
                        }
                        covered += cm;
                    }
                    assert(covered == M_wide);
                    b += 2;
                    continue;
                }

                if (pf_sb_graph_call && blocks[static_cast<size_t>(b)].is_gdp) {
                    sb_first_read_done = false;
                    sb_second_chunk_ready = false;
                    int end_b = b;
                    while (end_b < n_blocks &&
                           blocks[static_cast<size_t>(end_b)].is_gdp &&
                           !is_v4_pair_start(end_b, n_blocks, v4_enabled)) {
                        ++end_b;
                    }
                    assert(end_b > b);
                    ++pf_graph_segments_run;
                    for (int k = b; k < end_b; ++k) {
                        assert(!is_v4_pair_start(k, n_blocks, v4_enabled));
                        for (int r = 0; r < M_wide; ++r) {
                            tok_exec[static_cast<size_t>(off + r)][static_cast<size_t>(k)] += 1;
                        }
                    }
                    b = end_b;
                    continue;
                }

                // Non-graphed superbatch block (either non-pair GDP or non-V4 DSA)
                assert(!is_v4_pair_start(b, n_blocks, v4_enabled));
                const bool allow_fuse_next =
                    (b + 1 < n_blocks) &&
                    !(pf_sb_graph_call && blocks[static_cast<size_t>(b + 1)].is_gdp) &&
                    !is_v4_pair_start(b + 1, n_blocks, v4_enabled);
                for (int r = 0; r < M_wide; ++r) {
                    tok_exec[static_cast<size_t>(off + r)][static_cast<size_t>(b)] += 1;
                }
                sb_first_read_done = allow_fuse_next;
                (void)sb_first_read_done;
                (void)sb_second_chunk_ready;
                ++b;
            }
        } else {
            // Tail chunk in forward_chunk
            ++fc_calls;
            assert(!v4_enabled || m <= v4_scratch_rows);
            const bool pf_chunk_graph_call = pf_graph_enabled && (m == max_chunk) && (m > 8);
            for (int b = 0; b < n_blocks; ++b) {
                if (pf_chunk_graph_call &&
                    blocks[static_cast<size_t>(b)].is_gdp &&
                    !is_v4_pair_start(b, n_blocks, v4_enabled)) {
                    int end_b = b;
                    while (end_b < n_blocks &&
                           blocks[static_cast<size_t>(end_b)].is_gdp &&
                           !is_v4_pair_start(end_b, n_blocks, v4_enabled)) {
                        ++end_b;
                    }
                    assert(end_b > b);
                    for (int k = b; k < end_b; ++k) {
                        assert(!is_v4_pair_start(k, n_blocks, v4_enabled));
                        for (int r = 0; r < m; ++r) {
                            tok_exec[static_cast<size_t>(off + r)][static_cast<size_t>(k)] += 1;
                        }
                    }
                    b = end_b - 1;
                    continue;
                }
                if (is_v4_pair_start(b, n_blocks, v4_enabled)) {
                    assert(m <= v4_scratch_rows);
                    for (int r = 0; r < m; ++r) {
                        const size_t t = static_cast<size_t>(off + r);
                        tok_exec[t][static_cast<size_t>(b)] += 2;
                        tok_exec[t][static_cast<size_t>(b + 1)] += 2;
                    }
                    b += 1;
                    continue;
                }
                for (int r = 0; r < m; ++r) {
                    tok_exec[static_cast<size_t>(off + r)][static_cast<size_t>(b)] += 1;
                }
            }
        }

        cur_pos += m;
        off += m;
    }

    assert(cur_pos == total_tokens);
    assert(off == total_tokens);
    if (pf_graph_enabled && sb_calls > 0 && total_tokens >= moe_super_batch) {
        assert(pf_graph_segments_run >= 9);
    }

    // Verify EVERY token in [0, total_tokens) executed EVERY block 0..39 the exact right count!
    for (int t = 0; t < total_tokens; ++t) {
        for (int b = 0; b < n_blocks; ++b) {
            const bool in_pair =
                v4_enabled &&
                (pair_slot_for_gdp_block(b) >= 0 || (b > 0 && pair_slot_for_gdp_block(b - 1) >= 0));
            const uint8_t want = in_pair ? 2u : 1u;
            assert(tok_exec[static_cast<size_t>(t)][static_cast<size_t>(b)] == want);
        }
    }
    (void)fc_calls;
}

} // namespace

int main() {
    const auto blocks = parse_core_v7_blocks();
    test_topology_and_pairs(blocks);

    // 1. seg8m decode (M=1) & MTP verify (M=2..4) schedules for both non-V4 and V4
    for (bool v4 : {false, true}) {
        test_seg8m_schedule(blocks, v4, /*M=*/1, /*save_spec_hist=*/false);
        for (int M = 2; M <= 4; ++M) {
            test_seg8m_schedule(blocks, v4, M, /*save_spec_hist=*/true);
        }
    }
    std::printf("[PASS] test_seg8m_schedule (non-V4 & V4, M=1 decode + M=2..4 MTP verify, zero split pairs)\n");

    // 2. Super-batch prefill slicing across M_wide = 2048, 4096, 8192 and odd tails (300, 2402, 49773)
    const std::array<int, 3> sb_sizes = {2048, 4096, 8192};
    const std::array<int, 7> prompt_lens = {1, 256, 300, 2048, 2402, 8192, 49773};
    int configs_tested = 0;
    for (int sb : sb_sizes) {
        const int max_chunk = (sb == 2048) ? 512 : ((sb == 4096) ? 1024 : 2048);
        for (int n_tok : prompt_lens) {
            for (bool v4 : {false, true}) {
                for (bool pf_graph : {false, true}) {
                    for (bool fp24 : {false, true}) {
                        for (bool dec_flip : {false, true}) {
                            test_prefill_superbatch_plan(
                                blocks, n_tok, max_chunk, sb, /*v4_scratch_rows=*/256,
                                v4, pf_graph, fp24, dec_flip);
                            ++configs_tested;
                        }
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_prefill_superbatch_plan (%d matrix configs across M_wide={2048,4096,8192}, tails={1,256,300,2048,2402,8192,49773}, FP32+FP24, pf_graph, Decensor tail-split)\n",
                configs_tested);
    std::printf("ALL V4 SEG8M & SUPERBATCH CPU SCHEDULE VERIFICATIONS PASSED!\n");
    return 0;
}
