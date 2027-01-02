// ============================================================================
// Wave-108-A CPU Verification Suite (ASan + UBSan + -Werror, 0% GPU)
//
// Proves:
//   1. Disjoint 4-slot HBM2 partition arithmetic (4 x 1,550,208 = 6,200,832,
//      exact Box64 64-tok & pin_bitmap 32-tok alignment, 0 overlap, 0 OOB).
//   2. Append-only IPC protocol ABI (64 B cmd/rsp, 256 B header, 128 B batch hdr).
//   3. Live :4481 P0 fix #1: >16K (20K, 200K, 1.55M) B=4 slot capacity resolution
//      and hot-tier -> 2-MiB host partition spill plan (no throw > 16,384!).
//   4. Live :4481 P0 fix #2: chunked <=4096-row AppendKvChunk + dedicated
//      append_timeout_ms (survives slow append > decode timeout), split query vs
//      append RTT telemetry, and clean try_reconnect() recovery after timeout!
//   5. Breakthrough 1: Single-RPC DsaDecodeBatchSlots (B=1..4) bit-exact vs solo
//      (max_abs <= 1e-6), mixed hot+spilled B=4 routing, 0 cross-slot leakage.
//   6. Breakthrough 2: Long-context Prefill DSA offload (sub_m=8 tiled DsaPrefillChunk).
//   7. Breakthrough 3: ROLM V4 Pass-2 (DsaDecodeRolmR2=9 + kPro7FlagStashTopk,
//      0 indexer scans, fail-closed stash miss without disconnect) + LEND donor qo=7.
//   8. settings_registry.hpp key uniqueness and default values.
// ============================================================================

#include "nemochonk_pro7_ipc_client.hpp"
#include "pro7_ipc_protocol.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace hf::pro7_sidecar;
using namespace hf::nemochonk::pro7_ipc;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { \
        ++g_fail; \
        std::fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__, #cond); \
    } \
} while (0)

struct TempShm {
    std::string fs_path;
    int         fd = -1;
    uint8_t*    base = nullptr;
    size_t      bytes = Pro7ShmLayout::kTotalBytes;

    TempShm() {
        fs_path = "/dev/shm/megaslot_w108a_test_" + std::to_string(::getpid()) + ".shm";
        fd = ::open(fs_path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) std::abort();
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) std::abort();
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) std::abort();
        base = static_cast<uint8_t*>(p);
        std::memset(base, 0, bytes);
    }
    ~TempShm() {
        if (base) ::munmap(base, bytes);
        if (fd >= 0) ::close(fd);
        if (!fs_path.empty()) ::unlink(fs_path.c_str());
    }
};

// Pure-CPU exact reference mock sidecar supporting ALL Wave-108-A opcodes.
struct MockPro7Sidecar {
    uint8_t*        base = nullptr;
    Pro7ShmHeader*  hdr = nullptr;
    Pro7CmdRing*    cmd_ring = nullptr;
    Pro7RspRing*    rsp_ring = nullptr;
    uint8_t*        qo_slab = nullptr;
    uint8_t*        append_slab = nullptr;
    uint64_t        max_ctx = 6201031ull;

    std::atomic<bool>     stop{false};
    std::atomic<bool>     hang_mode{false};
    std::atomic<uint32_t> append_delay_ms{0u};
    std::atomic<uint64_t> bad_cmds{0u};
    std::atomic<uint64_t> append_rpcs{0u};
    std::atomic<uint64_t> batch_rpcs{0u};
    std::atomic<uint64_t> prefill_rpcs{0u};
    std::atomic<uint64_t> rolm_rpcs{0u};
    std::atomic<uint64_t> indexer_scans{0u};
    std::thread           worker;

    std::mutex data_mu;
    uint32_t num_slots = 1u;
    uint64_t slot_stride = 6201031ull;
    // Per-slot, per-layer synthetic scalar token value (stored in first byte of K4V2 & IdxI4).
    std::vector<uint8_t> tok_val[kMaxPro7Slots][kDsaLayers];
    std::vector<uint32_t> stashed_topk[kMaxPro7Slots][kDsaLayers];
    uint32_t stash_gen[kMaxPro7Slots][kDsaLayers]{};
    uint32_t stash_m[kMaxPro7Slots][kDsaLayers]{};

    static void synth_attend(
        uint32_t slot, uint32_t layer,
        const std::vector<uint8_t>& vals,
        const uint16_t* q_attn_fp16,
        const uint16_t* q_idx_fp16,
        const float* w_proj,
        uint32_t past_len, uint32_t hot_prefix_end, uint32_t topk,
        const std::vector<uint32_t>* forced_topk,
        uint32_t max_tok_excl,
        std::vector<uint32_t>* out_selected,
        uint16_t* out_o_fp16,
        float* out_lse_f32)
    {
        std::vector<uint32_t> sel;
        if (forced_topk) {
            for (uint32_t t : *forced_topk) {
                if (t < max_tok_excl && t < vals.size()) sel.push_back(t);
            }
        } else {
            const uint32_t lo = std::min<uint32_t>(hot_prefix_end, past_len);
            const uint32_t hi = std::min<uint32_t>(past_len, static_cast<uint32_t>(vals.size()));
            std::vector<std::pair<float, uint32_t>> scored;
            const float qw = w_proj ? (w_proj[0] + w_proj[1] + w_proj[2] + w_proj[3]) : 1.0f;
            const float q0 = q_idx_fp16 ? pro7_fp16_to_f32(q_idx_fp16[0]) : 1.0f;
            for (uint32_t t = lo; t < hi; ++t) {
                const float k_val = static_cast<float>(vals[t]) * 0.01f;
                const float sc = k_val * q0 * qw + 1e-4f * static_cast<float>((t * 17u + slot * 31u + layer) & 255u);
                scored.push_back({sc, t});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            const size_t k = std::min<size_t>(topk, scored.size());
            sel.reserve(k);
            for (size_t i = 0; i < k; ++i) sel.push_back(scored[i].second);
            if (out_selected) *out_selected = sel;
        }

        if (sel.empty()) {
            std::memset(out_o_fp16, 0, kQHeads * kHeadDim * sizeof(uint16_t));
            for (uint32_t h = 0; h < kQHeads; ++h) out_lse_f32[h] = -3.402823466e+38f;
            return;
        }

        for (uint32_t h = 0; h < kQHeads; ++h) {
            const float qh = pro7_fp16_to_f32(q_attn_fp16[h * kHeadDim]);
            double peak = -1e30;
            std::vector<double> logits(sel.size());
            for (size_t i = 0; i < sel.size(); ++i) {
                const float kv = static_cast<float>(vals[sel[i]]) * 0.01f;
                const double s = static_cast<double>(qh) * static_cast<double>(kv) * 0.25 + 0.01 * static_cast<double>(h);
                logits[i] = s;
                if (s > peak) peak = s;
            }
            double sum_w = 0.0;
            double v_acc = 0.0;
            for (size_t i = 0; i < sel.size(); ++i) {
                const double w = std::exp(logits[i] - peak);
                sum_w += w;
                v_acc += w * (static_cast<double>(vals[sel[i]]) * 0.005 + 0.001 * static_cast<double>(slot + 1u));
            }
            const float out_val = static_cast<float>(v_acc / sum_w);
            const uint16_t h16 = pro7_f32_to_fp16(out_val);
            for (uint32_t d = 0; d < kHeadDim; ++d) {
                out_o_fp16[h * kHeadDim + d] = h16;
            }
            out_lse_f32[h] = static_cast<float>(peak + std::log(sum_w));
        }
    }

    void start(uint8_t* shm_base) {
        base = shm_base;
        hdr = reinterpret_cast<Pro7ShmHeader*>(base + Pro7ShmLayout::kHeaderOffset);
        cmd_ring = reinterpret_cast<Pro7CmdRing*>(base + Pro7ShmLayout::kCmdRingOffset);
        rsp_ring = reinterpret_cast<Pro7RspRing*>(base + Pro7ShmLayout::kRspRingOffset);
        qo_slab = base + Pro7ShmLayout::kQoSlabOffset;
        append_slab = base + Pro7ShmLayout::kAppendSlabOffset;

        hdr->magic0 = kShmMagic0;
        hdr->magic1 = kShmMagic1;
        hdr->abi_ver = kShmAbiVer;
        hdr->arena_bytes = 15ull * kGiB;
        hdr->max_ctx = max_ctx;
        hdr->k_pro = 0u;
        hdr->flags = kPro7CapMultiSlot | kPro7CapRolmR2 | kPro7CapPrefillOffload;
        hdr->shutdown_flag.store(0u, std::memory_order_release);
        hdr->ready_flag.store(1u, std::memory_order_release);

        worker = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        if (hdr) hdr->shutdown_flag.store(1u, std::memory_order_release);
        if (worker.joinable()) worker.join();
    }

    void run() {
        while (!stop.load(std::memory_order_acquire)) {
            if (hang_mode.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            Pro7CmdDesc cmd{};
            if (!cmd_ring->try_pop(cmd)) {
                std::this_thread::yield();
                continue;
            }
            Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            rsp.payload_offset = cmd.payload_offset;
            rsp.layer = cmd.layer;
            rsp.status = static_cast<uint32_t>(Pro7Status::Ok);

            std::lock_guard<std::mutex> lk(data_mu);
            if (!validate_cmd(cmd, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes,
                              max_ctx, num_slots, slot_stride)) {
                bad_cmds.fetch_add(1u);
                rsp.status = static_cast<uint32_t>(Pro7Status::BadDesc);
                sign_rsp(rsp);
                while (!rsp_ring->try_push(rsp) && !stop.load()) {}
                continue;
            }

            const auto op = static_cast<Pro7Opcode>(cmd.opcode);
            if (op == Pro7Opcode::PingRttBench) {
                rsp.payload_bytes = cmd.payload_bytes;
                rsp.aux = cmd.aux;
            } else if (op == Pro7Opcode::ConfigureSlots) {
                const auto plan = Pro7SlotPartitionPlan::build(max_ctx, cmd.n_tokens);
                if (!plan.verify_disjoint()) {
                    rsp.status = static_cast<uint32_t>(Pro7Status::BadDesc);
                } else {
                    num_slots = plan.num_slots;
                    slot_stride = plan.slot_stride;
                    for (uint32_t s = 0; s < kMaxPro7Slots; ++s) {
                        for (uint32_t l = 0; l < kDsaLayers; ++l) {
                            tok_val[s][l].clear();
                            stashed_topk[s][l].clear();
                            stash_gen[s][l] = 0u;
                            stash_m[s][l] = 0u;
                        }
                    }
                    rsp.aux = static_cast<uint32_t>(slot_stride);
                }
            } else if (op == Pro7Opcode::ResetSeq) {
                const bool multi = (cmd.flags & kPro7FlagMultiSlot) != 0u;
                const uint32_t lyr = multi ? unpack_layer(cmd.layer) : cmd.layer;
                const uint32_t sl = multi ? unpack_slot(cmd.layer, cmd.flags) : ((num_slots == 1u) ? 0u : kSlotAll);
                const uint32_t s0 = (sl == kSlotAll) ? 0u : sl;
                const uint32_t s1 = (sl == kSlotAll) ? num_slots : (sl + 1u);
                const uint32_t l0 = (lyr == kLayerAll) ? 0u : lyr;
                const uint32_t l1 = (lyr == kLayerAll) ? kDsaLayers : (lyr + 1u);
                for (uint32_t s = s0; s < s1; ++s) {
                    for (uint32_t l = l0; l < l1; ++l) {
                        if (cmd.past_len < tok_val[s][l].size()) tok_val[s][l].resize(cmd.past_len);
                        stashed_topk[s][l].clear();
                        stash_gen[s][l] = 0u;
                    }
                }
                rsp.aux = cmd.past_len;
            } else if (op == Pro7Opcode::AppendKvChunk) {
                const uint32_t delay = append_delay_ms.load(std::memory_order_acquire);
                if (delay > 0u) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                append_rpcs.fetch_add(1u);
                const bool multi = (cmd.flags & kPro7FlagMultiSlot) != 0u;
                const uint32_t lyr = multi ? unpack_layer(cmd.layer) : cmd.layer;
                const uint32_t sl = unpack_slot(cmd.layer, cmd.flags);
                const uint8_t* pay = append_slab + cmd.payload_offset;
                const uint8_t* src_kv = pay + sizeof(AppendChunkHdr);
                auto& vec = tok_val[sl][lyr];
                if (vec.size() < cmd.past_len + cmd.n_tokens) vec.resize(cmd.past_len + cmd.n_tokens, 0u);
                for (uint32_t i = 0; i < cmd.n_tokens; ++i) {
                    vec[cmd.past_len + i] = src_kv[static_cast<size_t>(i) * kK4V2RowBytes];
                }
                rsp.payload_bytes = 0u;
                rsp.aux = static_cast<uint32_t>(vec.size());
            } else if (op == Pro7Opcode::DsaDecodeStep || op == Pro7Opcode::DsaPrefillChunk) {
                if (op == Pro7Opcode::DsaPrefillChunk) prefill_rpcs.fetch_add(1u);
                indexer_scans.fetch_add(1u);
                const bool multi = (cmd.flags & kPro7FlagMultiSlot) != 0u;
                const uint32_t lyr = multi ? unpack_layer(cmd.layer) : cmd.layer;
                const uint32_t sl = unpack_slot(cmd.layer, cmd.flags);
                const uint32_t M = cmd.n_tokens;
                const bool causal = (cmd.flags & kPro7FlagCausal) != 0u;
                const uint32_t hot_end = (cmd.flags & kPro7FlagHotPrefix) ? cmd.aux : 0u;
                const uint8_t* req = qo_slab + cmd.payload_offset;
                const auto* qa = reinterpret_cast<const uint16_t*>(req);
                const auto* qi = reinterpret_cast<const uint16_t*>(req + decode_q_attn_bytes(M));
                const auto* wp = reinterpret_cast<const float*>(req + decode_q_attn_bytes(M) + decode_q_idx_bytes(M));
                std::vector<uint8_t> out_buf(decode_rsp_bytes(M), 0u);
                auto* ao = reinterpret_cast<uint16_t*>(out_buf.data());
                auto* lo = reinterpret_cast<float*>(out_buf.data() + decode_attn_out_bytes(M));
                for (uint32_t m = 0; m < M; ++m) {
                    const uint32_t vis_end = causal ? (cmd.past_len + m + 1u) : cmd.past_len;
                    std::vector<uint32_t> sel;
                    synth_attend(sl, lyr, tok_val[sl][lyr],
                                 qa + m * kQHeads * kHeadDim,
                                 qi + m * kIdxHeads * kIdxDim,
                                 wp + m * kIdxHeads,
                                 vis_end, hot_end, cmd.topk,
                                 nullptr, 0xFFFFFFFFu,
                                 (cmd.flags & kPro7FlagStashTopk) ? &sel : nullptr,
                                 ao + m * kQHeads * kHeadDim,
                                 lo + m * kQHeads);
                    if ((cmd.flags & kPro7FlagStashTopk) && m == M - 1u) {
                        stashed_topk[sl][lyr] = sel;
                        stash_m[sl][lyr] = M;
                        uint32_t ng = stash_gen[sl][lyr] + 1u;
                        if (ng == 0u) ng = 1u;
                        stash_gen[sl][lyr] = ng;
                        rsp.reserved = ng;
                    }
                }
                std::memcpy(qo_slab + cmd.payload_offset, out_buf.data(), out_buf.size());
                rsp.payload_bytes = static_cast<uint32_t>(out_buf.size());
            } else if (op == Pro7Opcode::DsaDecodeBatchSlots) {
                batch_rpcs.fetch_add(1u);
                indexer_scans.fetch_add(1u);
                const uint32_t lyr = cmd.layer;
                const uint32_t N = cmd.n_tokens;
                const uint8_t* req = qo_slab + cmd.payload_offset;
                Pro7BatchSlotsHdr bhdr{};
                std::memcpy(&bhdr, req, sizeof(bhdr));
                const uint8_t* pay = req + sizeof(bhdr);
                const auto* qa = reinterpret_cast<const uint16_t*>(pay);
                const auto* qi = reinterpret_cast<const uint16_t*>(pay + decode_q_attn_bytes(N));
                const auto* wp = reinterpret_cast<const float*>(pay + decode_q_attn_bytes(N) + decode_q_idx_bytes(N));
                std::vector<uint8_t> out_buf(batch_slots_rsp_bytes(N), 0u);
                auto* ao = reinterpret_cast<uint16_t*>(out_buf.data());
                auto* lo = reinterpret_cast<float*>(out_buf.data() + decode_attn_out_bytes(N));
                for (uint32_t i = 0; i < N; ++i) {
                    const auto& e = bhdr.entries[i];
                    synth_attend(e.slot_id, lyr, tok_val[e.slot_id][lyr],
                                 qa + i * kQHeads * kHeadDim,
                                 qi + i * kIdxHeads * kIdxDim,
                                 wp + i * kIdxHeads,
                                 e.past_len, e.hot_prefix_end, e.topk,
                                 nullptr, 0xFFFFFFFFu, nullptr,
                                 ao + i * kQHeads * kHeadDim,
                                 lo + i * kQHeads);
                }
                std::memcpy(qo_slab + cmd.payload_offset, out_buf.data(), out_buf.size());
                rsp.payload_bytes = static_cast<uint32_t>(out_buf.size());
            } else if (op == Pro7Opcode::DsaDecodeRolmR2) {
                rolm_rpcs.fetch_add(1u);
                // ZERO indexer scans!
                const bool multi = (cmd.flags & kPro7FlagMultiSlot) != 0u;
                const uint32_t lyr = multi ? unpack_layer(cmd.layer) : cmd.layer;
                const uint32_t sl = unpack_slot(cmd.layer, cmd.flags);
                const bool is_lend = (cmd.flags & kPro7FlagLendDonor) != 0u;
                const uint32_t gen = stash_gen[sl][lyr];
                if (gen == 0u || (!is_lend && cmd.aux != 0u && cmd.aux != gen)) {
                    rsp.status = static_cast<uint32_t>(Pro7Status::OverflowFallback);
                    rsp.payload_bytes = 0u;
                    rsp.reserved = gen;
                } else {
                    const uint32_t M = cmd.n_tokens;
                    const auto* qa = reinterpret_cast<const uint16_t*>(qo_slab + cmd.payload_offset);
                    std::vector<uint8_t> out_buf(decode_rsp_bytes(M), 0u);
                    auto* ao = reinterpret_cast<uint16_t*>(out_buf.data());
                    auto* lo = reinterpret_cast<float*>(out_buf.data() + decode_attn_out_bytes(M));
                    const uint32_t max_excl = is_lend ? cmd.aux : 0xFFFFFFFFu;
                    for (uint32_t m = 0; m < M; ++m) {
                        synth_attend(sl, lyr, tok_val[sl][lyr],
                                     qa + m * kQHeads * kHeadDim,
                                     nullptr, nullptr, 0u, 0u, cmd.topk,
                                     &stashed_topk[sl][lyr], max_excl, nullptr,
                                     ao + m * kQHeads * kHeadDim,
                                     lo + m * kQHeads);
                    }
                    std::memcpy(qo_slab + cmd.payload_offset, out_buf.data(), out_buf.size());
                    rsp.payload_bytes = static_cast<uint32_t>(out_buf.size());
                    rsp.reserved = gen;
                }
            } else if (op == Pro7Opcode::Shutdown) {
                sign_rsp(rsp);
                while (!rsp_ring->try_push(rsp) && !stop.load()) {}
                break;
            }
            sign_rsp(rsp);
            while (!rsp_ring->try_push(rsp) && !stop.load()) {}
        }
    }
};

void test_partition_and_protocol() {
    // 1. Solo B=1 exact backward compatibility
    const auto p1 = Pro7SlotPartitionPlan::build(6201031ull, 1u);
    CHECK(p1.verify_disjoint());
    CHECK(p1.num_slots == 1u);
    CHECK(p1.slot_stride == 6201031ull);
    CHECK(p1.slot_base(0u) == 0ull);
    CHECK(p1.slot_end(0u) == 6201031ull);

    // 2. B=4 disjoint 64-tok Box64 & 32-tok pin_bitmap aligned partition (4 x 1,550,208 = 6,200,832)
    const auto p4 = Pro7SlotPartitionPlan::build(6201031ull, 4u);
    CHECK(p4.verify_disjoint());
    CHECK(p4.num_slots == 4u);
    CHECK(p4.slot_stride == 1550208ull);
    CHECK((p4.slot_stride % kBoxBlockSize) == 0ull);
    CHECK((p4.slot_stride % 32ull) == 0ull);
    CHECK(p4.slot_stride * p4.num_slots == 6200832ull);
    CHECK(p4.slot_stride * p4.num_slots <= 6201031ull);
    for (uint32_t a = 0; a < 4u; ++a) {
        CHECK(p4.slot_end(a) <= 6201031ull);
        for (uint32_t b = a + 1u; b < 4u; ++b) {
            CHECK(p4.slot_end(a) <= p4.slot_base(b)); // 0 overlap!
        }
    }

    // 3. Invalid counts fail closed
    CHECK(!Pro7SlotPartitionPlan::build(6201031ull, 0u).verify_disjoint());
    CHECK(!Pro7SlotPartitionPlan::build(6201031ull, 5u).verify_disjoint());
    CHECK(!Pro7SlotPartitionPlan::build(128ull, 4u).verify_disjoint()); // < 64 per slot

    // 4. Layer/slot packing round-trip
    for (uint32_t l = 0; l < kDsaLayers; ++l) {
        for (uint32_t s = 0; s < kMaxPro7Slots; ++s) {
            const uint32_t packed = pack_layer_slot(l, s);
            CHECK(unpack_layer(packed) == l);
            CHECK(unpack_slot(packed, kPro7FlagMultiSlot) == s);
            CHECK(unpack_slot(l, 0u) == 0u); // legacy solo unpacks slot 0
        }
    }
    CHECK(unpack_layer(pack_layer_slot(kLayerAll, kSlotAll)) == kLayerAll);
    CHECK(unpack_slot(pack_layer_slot(kLayerAll, kSlotAll), kPro7FlagMultiSlot) == kSlotAll);
}

void test_live_p0_slot_cap_and_mixed_routing() {
    // Regression test for live :4481 W108-Pi1 crash: prefill_slot_range > 16,384 under HugePage Unlock!
    BatchSlotEffectiveCapInput in{};
    in.batch_slab_mode = false;
    in.w49a_batch_hot_active = true;
    in.w49a_batch_spilled_active = false;
    in.batch_host_2mib_spill_ready = true;
    in.batch_hugepage_and_unlock = true;
    in.pro7_b4_multi_slot_active = false;
    in.slot_hot_vram_cap = 16384;
    in.pageable_slot_cap = 2097152;
    in.batch_unlocked_slot_cap = 262144;

    // <= 16,384 stays hot, no spill
    in.needed_end = 16384;
    auto p16 = resolve_batch_effective_slot_cap(in);
    CHECK(p16.admissible);
    CHECK(!p16.needs_multislot_spill);
    CHECK(p16.active_phys_stride == 16384);

    // 20,000 (> 16K!) -> admissible + triggers clean multi-slot spill to 2-MiB host partition!
    in.needed_end = 20000;
    auto p20 = resolve_batch_effective_slot_cap(in);
    CHECK(p20.admissible);
    CHECK(p20.needs_multislot_spill);
    CHECK(p20.active_phys_stride == 2097152);
    CHECK(p20.max_admissible_cap == 262144);

    // 200,000 -> admissible + clean spill!
    in.needed_end = 200000;
    auto p200 = resolve_batch_effective_slot_cap(in);
    CHECK(p200.admissible);
    CHECK(p200.needs_multislot_spill);
    CHECK(p200.active_phys_stride == 2097152);

    // With NEFON_PRO7_B4_MULTI_SLOT=1 (slot_stride = 1,550,208): unlocks up to 1.55M per slot!
    in.pro7_b4_multi_slot_active = true;
    in.pro7_slot_stride = 1550208ull;
    in.needed_end = 1550208;
    auto p155 = resolve_batch_effective_slot_cap(in);
    CHECK(p155.admissible);
    CHECK(p155.needs_multislot_spill);
    CHECK(p155.max_admissible_cap == 1550208);

    // Exceeding 1,550,208 fails closed!
    in.needed_end = 1550209;
    CHECK(!resolve_batch_effective_slot_cap(in).admissible);

    // Post-spill (w49a_batch_hot_active=false, w49a_batch_spilled_active=true): B=4 stays active!
    in.w49a_batch_hot_active = false;
    in.w49a_batch_spilled_active = true;
    in.needed_end = 200000;
    auto p_post = resolve_batch_effective_slot_cap(in);
    CHECK(p_post.admissible);
    CHECK(!p_post.needs_multislot_spill);
    CHECK(p_post.active_phys_stride == 2097152);

    // Mixed hot+spilled B=4 routing: slot 0 hot (8K on XTX), slots 1..3 spilled (200K on Pro VII)
    for (int s = 0; s < 4; ++s) {
        BatchSlotRouteInput ri{};
        ri.slot_id = s;
        ri.row_len = (s == 0) ? 8192 : 200000;
        ri.dsa_topk = 2048;
        ri.slot_hot_vram_cap = 16384;
        ri.pro7_num_slots = 4u;
        ri.pro7_slot_stride = 1550208ull;
        ri.hot_vram_tier_active = true;
        ri.pro7_b4_multi_slot_ready = true;
        const auto rd = route_batch_slot_dsa(ri);
        CHECK(rd.valid);
        if (s == 0) {
            CHECK(rd.route == BatchSlotDsaRoute::LocalHotVram);
            CHECK(rd.hot_prefix_end == 8192u);
        } else {
            CHECK(rd.route == BatchSlotDsaRoute::Pro7Hbm2);
            CHECK(rd.hot_prefix_end == 16384u);
        }
    }
    // Cycle mask / tombstone / OOB -> fail closed to LocalHostDdr5
    {
        BatchSlotRouteInput ri{};
        ri.slot_id = 2; ri.row_len = 200000; ri.slot_hot_vram_cap = 16384;
        ri.pro7_num_slots = 4u; ri.pro7_slot_stride = 1550208ull;
        ri.pro7_b4_multi_slot_ready = true; ri.slot_has_cycle_mask = true;
        CHECK(route_batch_slot_dsa(ri).route == BatchSlotDsaRoute::LocalHostDdr5);
        ri.slot_has_cycle_mask = false; ri.row_len = 1600000;
        CHECK(route_batch_slot_dsa(ri).route == BatchSlotDsaRoute::LocalHostDdr5);
    }
}

void test_ipc_loopback_all_breakthroughs() {
    TempShm shm;
    MockPro7Sidecar sidecar;
    sidecar.start(shm.base);

    Pro7IpcClient client;
    CHECK(client.connect(shm.fs_path, /*timeout_ms=*/80u, /*append_timeout_ms=*/600u));
    CHECK(client.connected());
    CHECK(client.supports_multi_slot());
    CHECK(client.supports_rolm_r2());
    CHECK(client.supports_prefill_offload());

    // Configure 4 disjoint slots (4 x 1,550,208)
    CHECK(client.configure_slots(4u));
    CHECK(client.num_slots() == 4u);
    CHECK(client.slot_stride() == 1550208ull);

    // Populate 4 slots with distinct deterministic payloads (layer 0 and donor layer 7)
    constexpr uint32_t kRows[4] = {128u, 192u, 256u, 160u};
    for (uint32_t s = 0; s < 4u; ++s) {
        std::vector<uint8_t> kv(kRows[s] * kK4V2RowBytes, 0u);
        std::vector<uint8_t> idx(kRows[s] * kIdxI4RowBytes, 0u);
        for (uint32_t r = 0; r < kRows[s]; ++r) {
            kv[r * kK4V2RowBytes] = static_cast<uint8_t>((s * 53u + r * 7u + 11u) & 0xFFu);
            idx[r * kIdxI4RowBytes] = kv[r * kK4V2RowBytes];
        }
        CHECK(client.append_kv_rows_slot(s, 0u, 0u, kRows[s], kv.data(), idx.data()));
        CHECK(client.append_kv_rows_slot(s, 7u, 0u, kRows[s], kv.data(), idx.data()));
    }

    // 1. Batched B=4 packed RPC vs 4 solo per-slot RPCs: exact match (max_abs <= 1e-6)
    constexpr size_t kQRow = kQHeads * kHeadDim;
    constexpr size_t kIdxRow = kIdxHeads * kIdxDim;
    std::vector<float> q_all(4 * kQRow), qi_all(4 * kIdxRow), w_all(4 * kIdxHeads);
    for (size_t i = 0; i < q_all.size(); ++i) q_all[i] = 0.05f * static_cast<float>((i % 19u) + 1u);
    for (size_t i = 0; i < qi_all.size(); ++i) qi_all[i] = 0.1f * static_cast<float>((i % 11u) + 1u);
    for (size_t i = 0; i < w_all.size(); ++i) w_all[i] = 0.25f * static_cast<float>((i % 5u) + 1u);

    std::vector<float> o_solo(4 * kQRow, 0.0f), lse_solo(4 * kQHeads, 0.0f);
    for (uint32_t s = 0; s < 4u; ++s) {
        CHECK(client.attend_remote_dsa_slot(
            s, 0u, 1u,
            q_all.data() + s * kQRow, w_all.data() + s * kIdxHeads, kRows[s],
            o_solo.data() + s * kQRow, lse_solo.data() + s * kQHeads,
            qi_all.data() + s * kIdxRow, 64u, 0u));
    }

    std::vector<float> o_batch(4 * kQRow, 0.0f), lse_batch(4 * kQHeads, 0.0f);
    BatchSlotQuery bq[4];
    for (uint32_t s = 0; s < 4u; ++s) {
        bq[s].slot_id = s;
        bq[s].max_pos = kRows[s];
        bq[s].hot_prefix_end = 0u;
        bq[s].topk = 64u;
        bq[s].query_f32 = q_all.data() + s * kQRow;
        bq[s].query_idx_f32 = qi_all.data() + s * kIdxRow;
        bq[s].weights_f32 = w_all.data() + s * kIdxHeads;
        bq[s].out_o_f32 = o_batch.data() + s * kQRow;
        bq[s].out_lse_f32 = lse_batch.data() + s * kQHeads;
    }
    const uint64_t batch_before = sidecar.batch_rpcs.load();
    CHECK(client.attend_remote_dsa_batch_slots(0u, bq, 4u));
    CHECK(sidecar.batch_rpcs.load() == batch_before + 1u); // SINGLE RPC for all 4 slots!

    float max_abs_o = 0.0f, max_abs_lse = 0.0f;
    for (size_t i = 0; i < o_solo.size(); ++i) max_abs_o = std::max(max_abs_o, std::fabs(o_solo[i] - o_batch[i]));
    for (size_t i = 0; i < lse_solo.size(); ++i) max_abs_lse = std::max(max_abs_lse, std::fabs(lse_solo[i] - lse_batch[i]));
    CHECK(max_abs_o <= 1e-6f);
    CHECK(max_abs_lse <= 1e-6f);

    // Zero cross-slot leakage: reset slot 1 & truncate slot 2 -> slots 0 and 3 remain BIT-EXACT!
    CHECK(client.reset_slot(1u));
    CHECK(client.truncate_slot(2u, 32u));
    std::vector<float> o_s0(kQRow, 0.0f), lse_s0(kQHeads, 0.0f);
    std::vector<float> o_s3(kQRow, 0.0f), lse_s3(kQHeads, 0.0f);
    CHECK(client.attend_remote_dsa_slot(0u, 0u, 1u, q_all.data(), w_all.data(), kRows[0], o_s0.data(), lse_s0.data(), qi_all.data(), 64u, 0u));
    CHECK(client.attend_remote_dsa_slot(3u, 0u, 1u, q_all.data() + 3 * kQRow, w_all.data() + 3 * kIdxHeads, kRows[3], o_s3.data(), lse_s3.data(), qi_all.data() + 3 * kIdxRow, 64u, 0u));
    for (size_t i = 0; i < kQRow; ++i) CHECK(o_s0[i] == o_solo[i]);
    for (size_t i = 0; i < kQRow; ++i) CHECK(o_s3[i] == o_solo[3 * kQRow + i]);

    // 2. Breakthrough 2: Long-Context Prefill DSA Offload (M=20 -> ceil(20 / kMaxDecodeM) tiled RPCs; 2 tiles: 12+8 at M=12)
    {
        constexpr uint32_t kPm = 20u;
        constexpr uint32_t kPast = 64u;
        std::vector<float> pq(kPm * kQRow, 0.15f), pqi(kPm * kIdxRow, 0.2f), pw(kPm * kIdxHeads, 0.5f);
        std::vector<float> po(kPm * kQRow, 0.0f), plse(kPm * kQHeads, 0.0f);
        const uint64_t pf_before = sidecar.prefill_rpcs.load();
        CHECK(client.attend_remote_prefill_chunk(0u, 0u, kPm, kPast, pq.data(), pqi.data(), pw.data(), po.data(), plse.data(), 32u, 0u));
        constexpr uint64_t kExpectTiles = (kPm + kMaxDecodeM - 1u) / kMaxDecodeM;
        CHECK(sidecar.prefill_rpcs.load() == pf_before + kExpectTiles); // ceil(20 / 12) == 2 tiles
        CHECK(client.stats(true).prefill_offload_calls == 1u);
        for (float v : plse) CHECK(std::isfinite(v));
    }

    // 3. Breakthrough 3: ROLM V4 Pass-2 (0 indexer scans!) + LEND donor qo=7 (F_end filter!)
    {
        uint32_t stash_gen = 0u;
        std::vector<float> o_p1(kQRow, 0.0f), lse_p1(kQHeads, 0.0f);
        CHECK(client.attend_remote_dsa_slot(
            0u, 7u, 1u, q_all.data(), w_all.data(), kRows[0],
            o_p1.data(), lse_p1.data(), qi_all.data(), 64u, 0u,
            kPro7FlagEden | kPro7FlagBox64 | kPro7FlagStashTopk, -1, -1, &stash_gen));
        CHECK(stash_gen >= 1u);

        const uint64_t scans_before = sidecar.indexer_scans.load();
        std::vector<float> o_r2(kQRow, 0.0f), lse_r2(kQHeads, 0.0f);
        const auto before = client.stats(true);
        CHECK(before.decode_calls > 0 && before.decode_rtt_us > 0);
        // Two micro replays and a macro replay share the same generation.
        for (int pass = 0; pass < 3; ++pass) {
            CHECK(client.attend_remote_dsa_rolm_r2(
                0u, 7u, 1u, q_all.data(), o_r2.data(), lse_r2.data(), stash_gen, 64u));
        }
        const auto after = client.stats(true);
        CHECK(after.rolm_calls == before.rolm_calls + 3 && after.rolm_rtt_us > 0);
        CHECK(after.decode_calls == before.decode_calls && after.decode_rtt_us == before.decode_rtt_us);
        CHECK(after.query_calls == before.query_calls + 3 && after.remote_calls == before.remote_calls + 3);
        CHECK(sidecar.indexer_scans.load() == scans_before); // ZERO indexer scans!
        float r2_err = 0.0f;
        for (size_t i = 0; i < kQRow; ++i) r2_err = std::max(r2_err, std::fabs(o_p1[i] - o_r2[i]));
        CHECK(r2_err <= 1e-6f);

        // Wrong stash generation fails closed WITHOUT disconnecting client!
        CHECK(!client.attend_remote_dsa_rolm_r2(0u, 7u, 1u, q_all.data(), o_r2.data(), lse_r2.data(), stash_gen + 99u, 64u));
        CHECK(client.connected());

        // LEND donor qo=7 with F_end=64 cutoff (0 indexer scans!)
        std::vector<float> o_lend(kQRow, 0.0f), lse_lend(kQHeads, 0.0f);
        CHECK(client.attend_remote_lend_donor_far(0u, 7u, 1u, q_all.data(), 64u, o_lend.data(), lse_lend.data(), 64u));
        CHECK(sidecar.indexer_scans.load() == scans_before); // ZERO indexer scans!
        for (float v : lse_lend) CHECK(std::isfinite(v));
    }

    // 4. Live :4481 P0 Pro VII disconnect killer:
    //    (a) 16K bulk append splits into 4x4096 chunks and survives 120 ms delay > 80 ms decode timeout!
    //    (b) Query avg_rtt_us is NOT polluted by slow 120 ms appends!
    {
        std::vector<uint8_t> big_kv(16384u * kK4V2RowBytes, 7u);
        std::vector<uint8_t> big_idx(16384u * kIdxI4RowBytes, 7u);
        const uint64_t app_before = sidecar.append_rpcs.load();
        sidecar.append_delay_ms.store(120u, std::memory_order_release);
        CHECK(client.append_kv_rows_slot(1u, 0u, 0u, 16384u, big_kv.data(), big_idx.data()));
        sidecar.append_delay_ms.store(0u, std::memory_order_release);
        CHECK(sidecar.append_rpcs.load() == app_before + 4u); // 16384 / 4096 == 4 chunked RPCs!
        CHECK(client.connected()); // DID NOT DISCONNECT despite 120ms > 80ms decode timeout!
        const auto st = client.stats(true);
        CHECK(st.avg_append_rtt_us > 10000.0);
        CHECK(st.append_calls == sidecar.append_rpcs.load() && st.append_rtt_us == st.avg_append_rtt_us);
        CHECK(st.avg_query_rtt_us < 10000.0); // unpolluted by slow appends!
        CHECK(std::fabs(st.avg_rtt_us - st.avg_query_rtt_us) < 1e-6);
    }

    //    (c) Simulated hang -> bounded decode timeout -> fail-closed -> try_reconnect() recovers 4-slot mode!
    {
        sidecar.hang_mode.store(true, std::memory_order_release);
        std::vector<float> o_fail(kQRow, 0.0f), lse_fail(kQHeads, 0.0f);
        CHECK(!client.attend_remote_dsa_slot(0u, 0u, 1u, q_all.data(), w_all.data(), kRows[0], o_fail.data(), lse_fail.data(), qi_all.data(), 64u, 0u));
        CHECK(!client.connected());
        CHECK(client.stats(true).last_error_timed_out);
        // Fast fail-closed while disconnected
        CHECK(!client.attend_remote_dsa_slot(0u, 0u, 1u, q_all.data(), w_all.data(), kRows[0], o_fail.data(), lse_fail.data(), qi_all.data(), 64u, 0u));

        // Sidecar recovers -> try_reconnect() restores connected + 4 slots cleanly!
        sidecar.hang_mode.store(false, std::memory_order_release);
        CHECK(client.try_reconnect());
        CHECK(client.connected());
        CHECK(client.num_slots() == 4u);
        CHECK(client.slot_stride() == 1550208ull);
        CHECK(client.stats(true).reconnect_count == 1u);
    }

    CHECK(sidecar.bad_cmds.load() == 0u);
    client.disconnect(true);
    sidecar.shutdown();
}

void test_settings_registry_uniqueness() {
    const auto& specs = hf::settings::registry();
    std::set<std::string_view> seen;
    bool found_b4 = false, found_pf = false, found_rolm = false, found_app_to = false;
    for (const auto& s : specs) {
        const std::string_view nm(s.name ? s.name : "");
        const std::string_view dv(s.default_value ? s.default_value : "");
        CHECK(seen.insert(nm).second); // 0 duplicate setting names!
        if (nm == "NEFON_PRO7_B4_MULTI_SLOT") {
            found_b4 = true;
            CHECK(dv == "0");
        } else if (nm == "NEFON_PRO7_PREFILL_DSA_OFFLOAD") {
            found_pf = true;
            CHECK(dv == "0");
        } else if (nm == "NEFON_PRO7_ROLM_LEND_RPC") {
            found_rolm = true;
            CHECK(dv == "0");
        } else if (nm == "NEFON_PRO7_APPEND_TIMEOUT_MS") {
            found_app_to = true;
            CHECK(dv == "2500");
        }
    }
    CHECK(found_b4 && found_pf && found_rolm && found_app_to);
}

} // namespace

int main() {
    test_partition_and_protocol();
    test_live_p0_slot_cap_and_mixed_routing();
    test_ipc_loopback_all_breakthroughs();
    test_settings_registry_uniqueness();

    std::printf("[W108-A Pro7 B=4 & LongCtx CPU] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
