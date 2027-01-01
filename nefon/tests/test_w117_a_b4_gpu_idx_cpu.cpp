// ============================================================================
// Wave-117 Track A CPU regression test. 0 % GPU. Build with
// -std=c++20 -march=native -fsanitize=address,undefined.
//
// NEFON_B4_SPILL_GPU_IDX=1 routes W49A spilled B=4 top-k through the existing W49A GPU scan
// (idx_k_cache + slot_phys_base[m] * row_bytes, max_seq_cap = batch_slot_cap, rows [0, row_last_pos])
// instead of run_avx512_slab_batch_idx() (gdp_slots[m] * pageable_slot_cap_, rows [0, row_len)).
// This test proves on a synthetic 4-slot disjoint INT4 idx pool at pos = 68,285:
//   (a) base/stride/bounds isolation for all 4 slots: the GPU-scan row window selected by the gate
//       returns exactly the same top-k set as the REAL AVX-512 host indexer (W115 fixed path) and
//       brute force, every slot finds its own needles (slot0: rows in [0, 32,768) AND
//       [32,768, 68,285) incl. the 32,767 / 32,768 boundary rows and the last row 68,284),
//       no id >= row_len, no read of poisoned rows beyond row_len or in peer partitions;
//       live-layout math (stride 2,097,152, slot3 base 6,291,456, 64-bit offsets) + packet guards.
//   (b) stride-0 guard preserved (pageable_slot_cap 0 / negative -> never GPU) + every other
//       fail-closed condition (slab, hot stride, kv_row_offset, pool too small, no ptr, FP8 idx).
//   (c) default OFF (opt_in = false): exhaustive sweep -> gate always false -> the engine takes the
//       122b715 branch decision bit-for-bit.
//   (d) +0 B XTX VRAM: the route allocates nothing (compile-time constant) and the partitions fit in
//       the already-registered native pinned idx pool.
// ============================================================================

#include "nemochonk_avx512_indexer.hpp"
#include "nemochonk_w115_b4_spill_idx.hpp"
#include "nemochonk_w117_b4_spill_gpu_idx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace aidx = hf::nemochonk::avx512_idx;
namespace w115 = hf::nemochonk::w115;
namespace w117 = hf::nemochonk::w117;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    }
}

constexpr int kSlots = 4;
constexpr int kPos = 68285;                 // live prompt length per slot [M, W115b]
constexpr int kHotCap = 32768;              // slot_hot_vram_cap_ (W108-A dual-zone / hot boundary)
constexpr int kTestStride = 73728;          // 288 blocks >= kPos (live stride 2,097,152 checked in (a2)/(d))
constexpr int kLiveStride = 2097152;        // pageable_slot_cap_ [C]
constexpr int kTopK = 2048;
constexpr int kBlk = aidx::kBlockSize;      // 256
constexpr size_t kRb = static_cast<size_t>(aidx::kRowBytesI4); // 72

// Needles per slot: both hot-boundary zones, the boundary rows themselves and the last row.
std::vector<int> needle_rows(int slot) {
    return {1000 + 97 * slot, 20000 + 911 * slot, kHotCap - 1, kHotCap, 50000 + 1303 * slot, kPos - 1};
}

struct Pool {
    std::vector<uint8_t> bytes; // one indexer layer: kSlots partitions of kTestStride rows
    std::vector<float> q;       // [kSlots][4 heads][128]
    std::vector<float> iw;      // [kSlots][4]
};

Pool make_pool() {
    Pool p;
    p.bytes.assign(static_cast<size_t>(kSlots) * kTestStride * kRb, 0);
    p.q.resize(static_cast<size_t>(kSlots) * aidx::kNumHeads * aidx::kHeadDim);
    p.iw.resize(static_cast<size_t>(kSlots) * aidx::kNumHeads);
    std::mt19937 rng(117u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float vals[aidx::kHeadDim];
    std::vector<std::vector<float>> dirs(kSlots, std::vector<float>(aidx::kHeadDim));
    for (int s = 0; s < kSlots; ++s) {
        float n2 = 0.0f;
        for (int d = 0; d < aidx::kHeadDim; ++d) { dirs[s][d] = nd(rng); n2 += dirs[s][d] * dirs[s][d]; }
        const float inv = 1.0f / std::sqrt(n2);
        for (int d = 0; d < aidx::kHeadDim; ++d) dirs[s][d] *= inv;
        for (int h = 0; h < aidx::kNumHeads; ++h) {
            for (int d = 0; d < aidx::kHeadDim; ++d) {
                p.q[(static_cast<size_t>(s) * aidx::kNumHeads + h) * aidx::kHeadDim + d] = 4.0f * dirs[s][d];
            }
            p.iw[static_cast<size_t>(s) * aidx::kNumHeads + h] = 0.25f;
        }
    }
    for (int s = 0; s < kSlots; ++s) {
        uint8_t* base = p.bytes.data() + w115::b4_slot_row_base(s, kTestStride) * kRb;
        const auto nr = needle_rows(s);
        for (int r = 0; r < kTestStride; ++r) {
            if (r < kPos) {
                for (int d = 0; d < aidx::kHeadDim; ++d) vals[d] = 0.3f * nd(rng);
                if (std::find(nr.begin(), nr.end(), r) != nr.end()) {
                    for (int d = 0; d < aidx::kHeadDim; ++d) vals[d] = 3.0f * dirs[s][d];
                }
            } else {
                // Poison beyond row_len: maximally attractive to EVERY slot's query -> any over-read
                // (bounds) or peer-partition read (aliasing) would surface in the top-k.
                for (int d = 0; d < aidx::kHeadDim; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t < kSlots; ++t) acc += dirs[t][d];
                    vals[d] = 2.0f * acc;
                }
            }
            aidx::pack_i4_row(vals, base + static_cast<size_t>(r) * kRb);
        }
    }
    return p;
}

// GPU-scan row window model: rows [slot_phys_base, slot_phys_base + row_last_pos] of the pool,
// exact F32 scorer (same as the indexer's ExactF32), ids relative to slot_phys_base.
std::set<int32_t> gpu_window_topk(const Pool& p, int q_slot, int32_t slot_phys_base, int32_t row_last_pos, int k) {
    aidx::PreparedQuery pq;
    aidx::prepare_query(p.q.data() + static_cast<size_t>(q_slot) * aidx::kNumHeads * aidx::kHeadDim,
                        p.iw.data() + static_cast<size_t>(q_slot) * aidx::kNumHeads, pq);
    const uint8_t* base = p.bytes.data() + static_cast<size_t>(slot_phys_base) * kRb;
    const int n = row_last_pos + 1;
    std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) {
        sc[static_cast<size_t>(r)] = {aidx::score_row_exact_avx512(pq, base + static_cast<size_t>(r) * kRb), r};
    }
    const int kk = std::min(k, n);
    std::partial_sort(sc.begin(), sc.begin() + kk, sc.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    std::set<int32_t> out;
    for (int i = 0; i < kk; ++i) out.insert(sc[static_cast<size_t>(i)].second);
    return out;
}

// REAL AVX-512 host indexer with the W115-fixed addressing (gdp_slot * stride, rows [0, row_len)).
std::set<int32_t> host_w115_topk(const Pool& p, aidx::Avx512SidIndexer& ix, int slot, int stride, int row_len) {
    const int32_t blks_per_slot = w115::b4_blocks_per_slot(stride, kBlk);
    const uint8_t* slot_idx_ptr = p.bytes.data() + w115::b4_slot_row_base(slot, stride) * kRb;
    const int32_t n_full = w115::b4_full_blocks(row_len, kBlk, blks_per_slot);
    const int32_t exp_blks = w115::b4_expected_blocks(row_len, kBlk, blks_per_slot);
    std::vector<aidx::Avx512BlockSummary> sums(static_cast<size_t>(std::max<int32_t>(1, exp_blks)));
    for (int32_t blk = 0; blk < n_full; ++blk) {
        aidx::build_block_summary_i4(slot_idx_ptr, row_len, blk, kBlk, sums[static_cast<size_t>(blk)], false);
    }
    if (exp_blks > n_full) {
        sums[static_cast<size_t>(n_full)].valid_count = static_cast<uint32_t>(row_len - n_full * kBlk);
        sums[static_cast<size_t>(n_full)].flags = aidx::kFlagMutableTail;
    }
    std::vector<int32_t> ids(kTopK, -1);
    const int32_t cnt = ix.query_topk_single_layer(
        p.q.data() + static_cast<size_t>(slot) * aidx::kNumHeads * aidx::kHeadDim,
        p.iw.data() + static_cast<size_t>(slot) * aidx::kNumHeads,
        slot_idx_ptr, sums.data(), row_len, exp_blks, kTopK, ids.data(),
        nullptr, nullptr, aidx::ScoreMode::ExactF32, true, false);
    return std::set<int32_t>(ids.begin(), ids.begin() + std::max(0, cnt));
}

constexpr w117::B4SpillGpuIdxLayout live_layout(int stride) {
    w117::B4SpillGpuIdxLayout l{};
    l.opt_in = true;
    l.batch_native_2mib = true;
    l.batch_slab_mode = false;
    l.pkt_slab_mode = true;
    l.idx_int4 = true;
    l.dev_idx_ptr_valid = true;
    l.kv_row_offset = 0;
    l.max_batch_slots = kSlots;
    l.pageable_slot_cap = stride;
    l.batch_slot_cap = stride;
    l.idx_row_bytes = kRb;
    l.idx_layer_bytes = static_cast<size_t>(kSlots) * static_cast<size_t>(stride) * kRb;
    return l;
}

// Packet exactly as forward_batch_decode() builds it in W49A spilled mode (phys_base = slot * eff_slot_cap).
struct Pkt {
    int32_t gdp_slots[16];
    int32_t slot_phys_base[16];
    int32_t row_lens[16];
    int32_t row_last_pos[16];
};

Pkt decode_pkt(int stride, int row_len) {
    Pkt k{};
    for (int b = 0; b < kSlots; ++b) {
        k.gdp_slots[b] = b;
        k.slot_phys_base[b] = b * stride;
        k.row_lens[b] = row_len;
        k.row_last_pos[b] = std::max(0, row_len - 1);
    }
    return k;
}

// Engine branch decision (nemochonk_engine.cu, W49A disjoint decode, idx top-k):
//   122b715: host = dsa_idx_is_host_ && avx512 && indexer && int4
//   W117-A : host = !w117_gpu_idx && (same)
bool legacy_takes_host(bool is_host, bool avx, bool ix, bool i4) { return is_host && avx && ix && i4; }
bool w117_takes_host(bool w117_gpu_idx, bool is_host, bool avx, bool ix, bool i4) {
    return !w117_gpu_idx && is_host && avx && ix && i4;
}

} // namespace

// ---------------------------------------------------------------- compile-time (d) + (b) --
static_assert(w117::kB4SpillGpuIdxExtraVramBytes == 0, "W117-A must allocate 0 B XTX VRAM");
static_assert(w117::b4_spill_gpu_idx_stride(live_layout(kLiveStride)) == kLiveStride, "live stride");
static_assert(w115::b4_slot_row_base(3, kLiveStride) == 6291456u, "slot3 base rows");
static_assert(w115::b4_slot_row_base(3, kLiveStride) * kRb == 452984832u, "slot3 base bytes (64-bit)");

int main() {
    std::printf("=== W117-A B=4 spilled GPU idx (CPU model, 0%% GPU) ===\n");

    // ------------------------------------------------------------ (a) isolation at pos 68,285
    {
        std::printf("[a] 4-slot base/stride/bounds isolation @ pos=%d, stride=%d\n", kPos, kTestStride);
        const Pool p = make_pool();
        aidx::Avx512SidIndexer ix;
        const auto lay = live_layout(kTestStride);
        const int stride = w117::b4_spill_gpu_idx_stride(lay);
        check(stride == kTestStride, "(a) gate eligible on valid spilled layout");
        const Pkt k = decode_pkt(kTestStride, kPos);
        check(w117::b4_spill_gpu_idx_packet_ok(k.gdp_slots, k.slot_phys_base, k.row_lens, k.row_last_pos,
                                               kSlots, stride, kSlots), "(a) decode packet accepted");
        for (int s = 0; s < kSlots; ++s) {
            const auto gpu = gpu_window_topk(p, s, k.slot_phys_base[s], k.row_last_pos[s], kTopK);
            const auto host = host_w115_topk(p, ix, s, stride, k.row_lens[s]);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "(a) slot%d GPU-window top-k == AVX-512 host top-k (W115)", s);
            check(gpu == host, msg);
            check(static_cast<int>(gpu.size()) == kTopK, "(a) full top-k count");
            bool all_needles = true;
            for (int r : needle_rows(s)) all_needles = all_needles && gpu.count(r) && host.count(r);
            std::snprintf(msg, sizeof(msg), "(a) slot%d finds all 6 own needles (both zones + boundary + last)", s);
            check(all_needles, msg);
            bool in_bounds = !gpu.empty() && *gpu.begin() >= 0 && *gpu.rbegin() < kPos;
            std::snprintf(msg, sizeof(msg), "(a) slot%d all ids in [0, row_len) -> no poison/over-read", s);
            check(in_bounds, msg);
            if (s == 0) {
                const int lo = static_cast<int>(std::count_if(gpu.begin(), gpu.end(), [](int32_t id) { return id < kHotCap; }));
                const int hi = static_cast<int>(gpu.size()) - lo;
                std::printf("    slot0: ids in [0,32768)=%d, in [32768,68285)=%d\n", lo, hi);
                check(lo > 0 && hi > 0, "(a) slot0 selects from BOTH [0,32768) and [32768,68285)");
            }
        }
        // Strict aliasing probe: a mis-based window (hot stride 32,768 instead of pageable stride) for slot 1..3
        // must be detectably different -> proves the test would catch cross-slot aliasing.
        for (int s = 1; s < kSlots; ++s) {
            const auto wrong = gpu_window_topk(p, s, s * kHotCap, kPos - 1, kTopK);
            bool lost = false;
            for (int r : needle_rows(s)) lost = lost || !wrong.count(r);
            check(lost, "(a) negative control: hot-stride aliasing loses own needles (test is sensitive)");
        }
        // Over-read control: a window one row too long for slot 0 picks up poison row kPos.
        const auto over = gpu_window_topk(p, 0, 0, kPos, kTopK);
        check(over.count(kPos) == 1, "(a) negative control: row_last_pos+1 over-read hits poison (test is sensitive)");

        // Live numbers: stride 2,097,152, slot3 base 6,291,456, packet guards.
        const int live = w117::b4_spill_gpu_idx_stride(live_layout(kLiveStride));
        Pkt L = decode_pkt(kLiveStride, kPos);
        check(live == kLiveStride, "(a2) live stride 2,097,152");
        check(w117::b4_spill_gpu_idx_packet_ok(L.gdp_slots, L.slot_phys_base, L.row_lens, L.row_last_pos,
                                               kSlots, live, kSlots), "(a2) live decode packet accepted");
        Pkt bad = L; bad.slot_phys_base[2] = 2 * kHotCap;
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) hot-stride base rejected");
        bad = L; bad.slot_phys_base[0] = kLiveStride; // slot0 row pointing into slot1
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) slot0 base != 0 rejected");
        bad = L; bad.gdp_slots[1] = 2;                // gdp_slot and phys base disagree
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) gdp_slot/phys_base mismatch rejected");
        bad = L; bad.row_lens[3] = kLiveStride + 1; bad.row_last_pos[3] = kLiveStride;
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) row_len > stride rejected");
        bad = L; bad.row_last_pos[1] = kPos;         // GPU would scan one row more than host
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) row_last_pos != row_len-1 rejected");
        bad = L; bad.row_lens[0] = 0; bad.row_last_pos[0] = -1;
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) empty row rejected");
        bad = L; bad.gdp_slots[3] = 4; bad.slot_phys_base[3] = 4 * kLiveStride;
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) slot >= max_batch_slots rejected");
        bad = L; bad.slot_phys_base[1] = -1;
        check(!w117::b4_spill_gpu_idx_packet_ok(bad.gdp_slots, bad.slot_phys_base, bad.row_lens, bad.row_last_pos,
                                                kSlots, live, kSlots), "(a2) negative base rejected");
        check(!w117::b4_spill_gpu_idx_packet_ok(L.gdp_slots, L.slot_phys_base, L.row_lens, L.row_last_pos,
                                                0, live, kSlots), "(a2) M=0 rejected");
        check(!w117::b4_spill_gpu_idx_packet_ok(nullptr, L.slot_phys_base, L.row_lens, L.row_last_pos,
                                                kSlots, live, kSlots), "(a2) null packet rejected");
        // Verify packet (M=8, 2 rows per slot, row_len n and n+1 at the same slot base) is accepted.
        Pkt V{};
        for (int m = 0; m < 8; ++m) {
            V.gdp_slots[m] = m / 2; V.slot_phys_base[m] = (m / 2) * kLiveStride;
            V.row_lens[m] = kPos + (m % 2); V.row_last_pos[m] = V.row_lens[m] - 1;
        }
        check(w117::b4_spill_gpu_idx_packet_ok(V.gdp_slots, V.slot_phys_base, V.row_lens, V.row_last_pos,
                                               8, live, kSlots), "(a2) M=8 verify packet accepted");
        // 262K upper class still inside the partition.
        Pkt big = decode_pkt(kLiveStride, 262144);
        check(w117::b4_spill_gpu_idx_packet_ok(big.gdp_slots, big.slot_phys_base, big.row_lens, big.row_last_pos,
                                               kSlots, live, kSlots), "(a2) 4x262,144 packet accepted");
    }

    // ------------------------------------------------------------ (b) stride-0 guard + fail-closed
    {
        std::printf("[b] stride-0 guard + fail-closed conditions\n");
        auto l = live_layout(kLiveStride);
        l.pageable_slot_cap = 0; l.batch_slot_cap = 0;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) pageable_slot_cap 0 -> stride 0 (W115 guard)");
        l = live_layout(kLiveStride); l.pageable_slot_cap = -5; l.batch_slot_cap = -5;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) negative cap -> stride 0");
        l = live_layout(kLiveStride); l.batch_slot_cap = kHotCap;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) GPU scan cap != pageable stride -> off");
        l = live_layout(kLiveStride); l.batch_slab_mode = true;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) NEFON_BATCH_SLAB_MODE -> off (slab path untouched)");
        l = live_layout(kLiveStride); l.pkt_slab_mode = false;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) shared-prefix packet -> off");
        l = live_layout(kLiveStride); l.batch_native_2mib = false;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) not spilled -> off");
        l = live_layout(kLiveStride); l.kv_row_offset = 1;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) kv_row_offset != 0 -> off");
        l = live_layout(kLiveStride); l.dev_idx_ptr_valid = false;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) no GPU-mapped idx pointer -> off");
        l = live_layout(kLiveStride); l.idx_int4 = false;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) FP8 idx -> off");
        l = live_layout(kLiveStride); l.idx_layer_bytes -= 1;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) slot3 partition not fully inside layer -> off");
        l = live_layout(kLiveStride); l.idx_row_bytes = 0;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) row_bytes 0 -> off (no div-by-zero)");
        l = live_layout(kLiveStride); l.max_batch_slots = 1;
        check(w117::b4_spill_gpu_idx_stride(l) == 0, "(b) B=1 -> off");
        // W115 host resolver unchanged.
        check(w115::b4_host_idx_slot_stride(false, 0, true, kLiveStride) == kLiveStride, "(b) W115 resolver intact");
        check(w115::b4_host_idx_slot_stride(false, 0, false, kLiveStride) == 0, "(b) W115 fail-closed intact");
        check(w115::b4_host_idx_slot_stride(false, 0, true, 0) == 0, "(b) W115 stride-0 intact");
    }

    // ------------------------------------------------------------ (c) default OFF invariance
    {
        std::printf("[c] default-OFF bit-identical branch decision (exhaustive)\n");
        int combos = 0;
        bool gate_never_on = true;
        bool branch_identical = true;
        const int caps[] = {-1, 0, kHotCap, kTestStride, kLiveStride};
        for (int bits = 0; bits < (1 << 9); ++bits) {
            for (int cap : caps) {
                for (int bcap : caps) {
                    w117::B4SpillGpuIdxLayout l{};
                    l.opt_in = false; // NEFON_B4_SPILL_GPU_IDX unset / 0
                    l.batch_native_2mib = bits & 1;
                    l.batch_slab_mode = bits & 2;
                    l.pkt_slab_mode = bits & 4;
                    l.idx_int4 = bits & 8;
                    l.dev_idx_ptr_valid = bits & 16;
                    l.kv_row_offset = (bits & 32) ? 7u : 0u;
                    l.max_batch_slots = (bits & 64) ? 4 : 2;
                    l.pageable_slot_cap = cap;
                    l.batch_slot_cap = bcap;
                    l.idx_row_bytes = kRb;
                    l.idx_layer_bytes = (bits & 128) ? size_t{1} << 40 : 0;
                    const bool is_host = bits & 256;
                    // Engine: the w117 block is only entered when the flag is set; model both guards.
                    const bool w117_gpu = l.opt_in && is_host && w117::b4_spill_gpu_idx_stride(l) > 0;
                    gate_never_on = gate_never_on && !w117_gpu && w117::b4_spill_gpu_idx_stride(l) == 0;
                    for (int av = 0; av < 8; ++av) {
                        const bool a = av & 1, x = av & 2, i4 = av & 4;
                        branch_identical = branch_identical &&
                            (w117_takes_host(w117_gpu, is_host, a, x, i4) == legacy_takes_host(is_host, a, x, i4));
                    }
                    ++combos;
                }
            }
        }
        std::printf("    combos=%d\n", combos);
        check(gate_never_on, "(c) opt_in=0 -> gate never eligible");
        check(branch_identical, "(c) opt_in=0 -> host/GPU branch choice identical to 122b715");
    }

    // ------------------------------------------------------------ (d) +0 B XTX VRAM
    {
        std::printf("[d] +0 B XTX VRAM\n");
        check(w117::kB4SpillGpuIdxExtraVramBytes == 0, "(d) extra VRAM bytes == 0");
        const size_t per_layer = static_cast<size_t>(kSlots) * static_cast<size_t>(kLiveStride) * kRb;
        std::printf("    native pinned idx partitions per layer: %zu B (host pool, pre-registered)\n", per_layer);
        check(per_layer == 603979776u, "(d) 4 x 2,097,152 x 72 B = 603,979,776 B per indexer layer (host)");
        const size_t slot3_last_byte = (w115::b4_slot_row_base(3, kLiveStride) + size_t(kPos) - 1) * kRb;
        check(slot3_last_byte + kRb <= per_layer, "(d) slot3 row 68,284 inside layer (64-bit)");
    }

    std::printf("=== W117-A: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
