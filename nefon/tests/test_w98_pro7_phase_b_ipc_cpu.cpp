// ============================================================================
// Wave-98 T2: Radeon Pro VII (16 GiB HBM2) Phase-B POSIX SHM IPC Client
// Standalone C++20 Loopback Integration & LSE Merge Verification (0% GPU)
//
// Compile & run with:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include -Inefon/pro7_sidecar
//       nefon/tests/test_w98_pro7_phase_b_ipc_cpu.cpp -pthread -lrt -o /tmp/test_w98
// ============================================================================

#include "nemochonk_pro7_ipc_client.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <random>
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
double g_max_lse_fp64_err = 0.0;
double g_max_loopback_wire_ref_err = 0.0;
double g_max_loopback_fp64_err = 0.0;
double g_avg_loopback_rtt_us = 0.0;

void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

// Guaranteed RAII POSIX shm segment matching megaslot-pro7-sidecar layout.
struct TempShmSegment {
    std::string posix_name;
    std::string fs_path;
    int         fd = -1;
    uint8_t*    ptr = nullptr;
    size_t      bytes = Pro7ShmLayout::kTotalBytes;
    bool        unlinked = false;

    explicit TempShmSegment(const char* tag) {
        const auto ns = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        posix_name = "/w98_pro7_t2_" + std::string(tag) + "_" +
                     std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                     std::to_string(ns);
        fs_path = "/dev/shm" + posix_name;

        fd = ::shm_open(posix_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return;
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
            cleanup();
            return;
        }
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            cleanup();
            return;
        }
        ptr = static_cast<uint8_t*>(p);
        std::memset(ptr, 0, Pro7ShmLayout::kHeaderRegion + Pro7ShmLayout::kCmdRingRegion + Pro7ShmLayout::kRspRingRegion);
    }

    Pro7ShmHeader* header() const noexcept {
        return reinterpret_cast<Pro7ShmHeader*>(ptr + Pro7ShmLayout::kHeaderOffset);
    }
    Pro7CmdRing* init_cmd_ring() const noexcept {
        return Pro7CmdRing::init_in_place(ptr + Pro7ShmLayout::kCmdRingOffset, Pro7ShmLayout::kCmdRingRegion);
    }
    Pro7RspRing* init_rsp_ring() const noexcept {
        return Pro7RspRing::init_in_place(ptr + Pro7ShmLayout::kRspRingOffset, Pro7ShmLayout::kRspRingRegion);
    }
    uint8_t* qo_slab() const noexcept { return ptr + Pro7ShmLayout::kQoSlabOffset; }
    uint8_t* append_slab() const noexcept { return ptr + Pro7ShmLayout::kAppendSlabOffset; }

    void cleanup() noexcept {
        if (ptr) {
            ::munmap(ptr, bytes);
            ptr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!unlinked && !posix_name.empty()) {
            (void)::shm_unlink(posix_name.c_str());
            unlinked = true;
        }
    }
    ~TempShmSegment() { cleanup(); }
};

// Monolithic FP64 FlashAttention helper for a single head row over tokens [0..n_tok).
struct MonoFp64Out {
    std::vector<double> o;
    double lse = -std::numeric_limits<double>::infinity();
};

MonoFp64Out monolithic_fp64_attn(
    const std::vector<double>& q,       // [D]
    const std::vector<double>& k,       // [n_tok, D]
    const std::vector<double>& v,       // [n_tok, D]
    size_t                     beg,
    size_t                     end,
    size_t                     head_dim,
    double                     scale)
{
    MonoFp64Out res;
    res.o.assign(head_dim, 0.0);
    if (beg >= end) {
        res.lse = -std::numeric_limits<double>::infinity();
        return res;
    }
    std::vector<double> logits(end - beg, 0.0);
    double max_l = -std::numeric_limits<double>::infinity();
    for (size_t t = beg; t < end; ++t) {
        double dot = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
            dot += q[d] * k[t * head_dim + d];
        }
        const double l = dot * scale;
        logits[t - beg] = l;
        if (l > max_l) max_l = l;
    }
    double sum_w = 0.0;
    for (size_t t = beg; t < end; ++t) {
        const double w = std::exp(logits[t - beg] - max_l);
        sum_w += w;
        for (size_t d = 0; d < head_dim; ++d) {
            res.o[d] += w * v[t * head_dim + d];
        }
    }
    const double inv = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
    for (size_t d = 0; d < head_dim; ++d) res.o[d] *= inv;
    res.lse = max_l + std::log(sum_w);
    return res;
}

// Background mock sidecar speaking the exact pro7_ipc_protocol.hpp SPSC ring ABI.
struct MockSidecar {
    TempShmSegment& seg;
    Pro7CmdRing*    cmd_ring = nullptr;
    Pro7RspRing*    rsp_ring = nullptr;
    uint64_t        max_ctx = 6201031ull;

    std::atomic<bool> stop{false};
    std::atomic<bool> hang_mode{false};
    std::atomic<bool> corrupt_ping_aux{false};
    std::atomic<bool> corrupt_rsp_checksum{false};
    std::atomic<bool> return_flt_max_empty_lse{false};
    std::atomic<uint64_t> append_cmds{0};
    std::atomic<uint64_t> decode_cmds{0};
    std::atomic<uint64_t> reset_cmds{0};
    std::atomic<uint64_t> last_reset_past_len{0};
    std::atomic<uint64_t> bad_cmds{0};
    std::atomic<uint64_t> ping_cmds{0};
    std::atomic<uint64_t> shutdown_cmds{0};
    std::atomic<uint64_t> last_decode_hot_prefix{0};

    std::mutex data_mu;
    std::array<std::vector<uint8_t>, kDsaLayers> kv_store;
    std::array<std::vector<uint8_t>, kDsaLayers> idx_store;
    std::array<uint32_t, kDsaLayers> past_len{};

    // Synthetic KV bank for exact FP64 FlashAttention loopback verification.
    size_t attn_dim = kHeadDim;
    size_t attn_heads = kQHeads;
    std::vector<double> synth_k; // [synth_toks, D]
    std::vector<double> synth_v; // [synth_toks, D]
    size_t synth_toks = 0;

    std::thread thr;

    MockSidecar(TempShmSegment& s, uint64_t max_tokens, uint32_t abi_ver = kShmAbiVer,
                uint32_t ready = 1u, uint32_t k_pro = 0u)
        : seg(s), max_ctx(max_tokens)
    {
        auto* hdr = seg.header();
        hdr->magic0 = kShmMagic0;
        hdr->magic1 = kShmMagic1;
        hdr->abi_ver = abi_ver;
        hdr->flags = 0u;
        hdr->arena_bytes = kArenaBytes;
        hdr->max_ctx = max_tokens;
        hdr->k_pro = k_pro;
        hdr->sidecar_pid = static_cast<uint32_t>(::getpid());
        hdr->shutdown_flag.store(0u, std::memory_order_relaxed);
        hdr->ready_flag.store(ready, std::memory_order_release);
        cmd_ring = seg.init_cmd_ring();
        rsp_ring = seg.init_rsp_ring();
    }

    void start() {
        thr = std::thread([this]() { run(); });
    }
    void join() {
        stop.store(true, std::memory_order_release);
        if (thr.joinable()) thr.join();
    }
    ~MockSidecar() { join(); }

    void run() {
        while (!stop.load(std::memory_order_acquire)) {
            if (hang_mode.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            Pro7CmdDesc cmd{};
            if (!cmd_ring->try_pop(cmd)) {
                std::this_thread::yield();
                continue;
            }
            if (!validate_cmd(cmd, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, max_ctx)) {
                bad_cmds.fetch_add(1u, std::memory_order_relaxed);
                Pro7RspDesc bad{};
                bad.seq = cmd.seq;
                bad.layer = cmd.layer;
                bad.status = static_cast<uint32_t>(Pro7Status::BadDesc);
                sign_rsp(bad);
                while (!rsp_ring->try_push(bad) && !stop.load(std::memory_order_acquire)) {}
                continue;
            }

            Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            rsp.payload_offset = cmd.payload_offset;
            rsp.layer = cmd.layer;
            rsp.status = static_cast<uint32_t>(Pro7Status::Ok);

            const auto op = static_cast<Pro7Opcode>(cmd.opcode);
            if (op == Pro7Opcode::PingRttBench) {
                ping_cmds.fetch_add(1u, std::memory_order_relaxed);
                rsp.payload_bytes = cmd.payload_bytes;
                rsp.aux = corrupt_ping_aux.load(std::memory_order_acquire) ? (cmd.aux ^ 1u) : cmd.aux;
            } else if (op == Pro7Opcode::AppendKvChunk) {
                append_cmds.fetch_add(1u, std::memory_order_relaxed);
                const uint8_t* pay = seg.append_slab() + cmd.payload_offset;
                AppendChunkHdr ah{};
                std::memcpy(&ah, pay, sizeof(ah));
                if (ah.n_tok != cmd.n_tokens || ah.n_skv != 0u) {
                    rsp.status = static_cast<uint32_t>(Pro7Status::BadDesc);
                } else {
                    const uint64_t k4v2_sz = align_up_u64(uint64_t{ah.n_tok} * kK4V2RowBytes, 64ull);
                    const uint8_t* src_kv = pay + sizeof(ah);
                    const uint8_t* src_idx = src_kv + k4v2_sz;
                    const size_t end_pos = static_cast<size_t>(cmd.past_len) + static_cast<size_t>(ah.n_tok);
                    std::lock_guard<std::mutex> lk(data_mu);
                    auto& kv_l = kv_store[cmd.layer];
                    auto& idx_l = idx_store[cmd.layer];
                    if (kv_l.size() < end_pos * kK4V2RowBytes) kv_l.resize(end_pos * kK4V2RowBytes, 0u);
                    if (idx_l.size() < end_pos * kIdxI4RowBytes) idx_l.resize(end_pos * kIdxI4RowBytes, 0u);
                    std::memcpy(kv_l.data() + static_cast<size_t>(cmd.past_len) * kK4V2RowBytes,
                                src_kv, static_cast<size_t>(ah.n_tok) * kK4V2RowBytes);
                    std::memcpy(idx_l.data() + static_cast<size_t>(cmd.past_len) * kIdxI4RowBytes,
                                src_idx, static_cast<size_t>(ah.n_tok) * kIdxI4RowBytes);
                    past_len[cmd.layer] = std::max(past_len[cmd.layer], static_cast<uint32_t>(end_pos));
                    rsp.aux = past_len[cmd.layer];
                }
            } else if (op == Pro7Opcode::DsaDecodeStep) {
                decode_cmds.fetch_add(1u, std::memory_order_relaxed);
                const uint32_t M = cmd.n_tokens;
                const uint32_t hot_end = ((cmd.flags & kPro7FlagHotPrefix) != 0u) ? cmd.aux : 0u;
                last_decode_hot_prefix.store(hot_end, std::memory_order_relaxed);
                const uint8_t* req = seg.qo_slab() + cmd.payload_offset;
                uint8_t* rbuf = seg.qo_slab() + cmd.payload_offset;
                std::vector<uint16_t> q_fp16(static_cast<size_t>(M) * kQHeads * kHeadDim);
                std::memcpy(q_fp16.data(), req, q_fp16.size() * sizeof(uint16_t));

                std::vector<uint16_t> o_fp16(static_cast<size_t>(M) * kQHeads * kHeadDim, 0u);
                std::vector<float> lse_out(static_cast<size_t>(M) * kQHeads,
                                           return_flt_max_empty_lse.load(std::memory_order_acquire)
                                               ? -3.402823466e+38f
                                               : -std::numeric_limits<float>::infinity());
                const size_t beg = std::min<size_t>(hot_end, synth_toks);
                const size_t end = std::min<size_t>(cmd.past_len, synth_toks);
                if (!return_flt_max_empty_lse.load(std::memory_order_acquire) && beg < end) {
                    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
                    std::vector<double> qd(kHeadDim);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t h = 0; h < kQHeads; ++h) {
                            const size_t base = (static_cast<size_t>(m) * kQHeads + h) * kHeadDim;
                            for (size_t d = 0; d < kHeadDim; ++d) {
                                qd[d] = static_cast<double>(pro7_fp16_to_f32(q_fp16[base + d]));
                            }
                            const auto mo = monolithic_fp64_attn(qd, synth_k, synth_v, beg, end, kHeadDim, scale);
                            for (size_t d = 0; d < kHeadDim; ++d) {
                                o_fp16[base + d] = pro7_f32_to_fp16(static_cast<float>(mo.o[d]));
                            }
                            lse_out[static_cast<size_t>(m) * kQHeads + h] = static_cast<float>(mo.lse);
                        }
                    }
                }
                std::memcpy(rbuf, o_fp16.data(), o_fp16.size() * sizeof(uint16_t));
                std::memcpy(rbuf + decode_attn_out_bytes(M), lse_out.data(), lse_out.size() * sizeof(float));
                rsp.payload_bytes = static_cast<uint32_t>(decode_rsp_bytes(M));
            } else if (op == Pro7Opcode::ResetSeq) {
                reset_cmds.fetch_add(1u, std::memory_order_relaxed);
                last_reset_past_len.store(cmd.past_len, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(data_mu);
                const uint32_t lb = (cmd.layer == kLayerAll) ? 0u : cmd.layer;
                const uint32_t le = (cmd.layer == kLayerAll) ? kDsaLayers : (cmd.layer + 1u);
                for (uint32_t l = lb; l < le; ++l) {
                    if (cmd.past_len == 0u) {
                        past_len[l] = 0u;
                        kv_store[l].clear();
                        idx_store[l].clear();
                    } else if (past_len[l] > cmd.past_len) {
                        past_len[l] = cmd.past_len;
                    }
                }
                rsp.aux = cmd.past_len;
            } else if (op == Pro7Opcode::Shutdown) {
                shutdown_cmds.fetch_add(1u, std::memory_order_relaxed);
                sign_rsp(rsp);
                while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {}
                break;
            }

            sign_rsp(rsp);
            if (corrupt_rsp_checksum.load(std::memory_order_acquire)) {
                rsp.checksum ^= 0xDEADBEEFULL;
            }
            while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {}
        }
    }
};

void test_settings_and_paths() {
    size_t n_dual = 0, n_shm = 0, n_to = 0;
    for (const auto& e : hf::settings::registry()) {
        const std::string_view k(e.name);
        if (k == "NEFON_PRO7_DUAL_GPU") { ++n_dual; CHECK(std::string_view(e.default_value) == "0"); }
        if (k == "NEFON_PRO7_SHM_NAME") { ++n_shm; CHECK(std::string_view(e.default_value) == ""); }
        if (k == "NEFON_PRO7_TIMEOUT_MS") {
            ++n_to;
            CHECK(std::string_view(e.default_value) == "250");
            CHECK(e.min_value == 10.0 && e.max_value == 5000.0);
        }
    }
    CHECK(n_dual == 1u && n_shm == 1u && n_to == 1u);

    CHECK(normalize_shm_path("") == "/dev/shm/megaslot_pro7.shm");
    CHECK(normalize_shm_path("pro7_x.shm") == "/dev/shm/pro7_x.shm");
    CHECK(normalize_shm_path("/pro7_x.shm") == "/dev/shm/pro7_x.shm");
    CHECK(normalize_shm_path("/dev/shm/pro7_x.shm") == "/dev/shm/pro7_x.shm");
    CHECK(normalize_shm_path("../escape").empty());
    CHECK(normalize_shm_path("/tmp/not_shm").empty());
    CHECK(clamp_timeout_ms(1u) == 10u);
    CHECK(clamp_timeout_ms(250u) == 250u);
    CHECK(clamp_timeout_ms(99999u) == 5000u);
}

void test_missing_and_mismatched_fail_closed() {
    // Missing shm segment -> instant fail-closed
    Pro7IpcClient client;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(!client.connect("/dev/shm/definitely_nonexistent_w98_pro7_999999.shm", 20u));
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 50);
    CHECK(!client.connected());
    CHECK(client.stats(true).fallback_count == 1u);

    // Bad magic
    {
        TempShmSegment seg("badmagic");
        CHECK(seg.ptr != nullptr);
        auto* hdr = seg.header();
        hdr->magic0 = 0x12345678u;
        hdr->magic1 = kShmMagic1;
        hdr->abi_ver = kShmAbiVer;
        hdr->arena_bytes = kArenaBytes;
        hdr->max_ctx = 1024;
        hdr->ready_flag.store(1u, std::memory_order_release);
        CHECK(!client.connect(seg.fs_path, 20u));
        CHECK(!client.connected());
    }

    // Version mismatch
    {
        TempShmSegment seg("badver");
        MockSidecar sidecar(seg, 6201031ull, /*abi_ver=*/kShmAbiVer + 1u);
        sidecar.start();
        CHECK(!client.connect(seg.posix_name, 20u));
        CHECK(!client.connected());
        sidecar.join();
    }

    // Ready flag == 0
    {
        TempShmSegment seg("notready");
        MockSidecar sidecar(seg, 6201031ull, kShmAbiVer, /*ready=*/0u);
        sidecar.start();
        CHECK(!client.connect(seg.fs_path, 20u));
        CHECK(!client.connected());
        sidecar.join();
    }

    // Handshake aux mismatch
    {
        TempShmSegment seg("badping");
        MockSidecar sidecar(seg, 6201031ull);
        sidecar.corrupt_ping_aux.store(true, std::memory_order_release);
        sidecar.start();
        CHECK(!client.connect(seg.fs_path, 50u));
        CHECK(!client.connected());
        sidecar.join();
    }
}

void test_pure_lse_merge_fp64_reference() {
    std::mt19937 rng(9802u);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr size_t kD = 256u;
    constexpr size_t kSeq = 48u;
    constexpr size_t kSplit = 19u;
    const double scale = 1.0 / std::sqrt(static_cast<double>(kD));

    for (size_t M : {size_t{1}, size_t{2}, size_t{3}, size_t{4}}) {
        for (size_t H : {size_t{16}, size_t{128}}) {
            const size_t rows = M * H;
            std::vector<float> o_loc(rows * kD), o_rem(rows * kD), o_out(rows * kD);
            std::vector<float> l_loc(rows), l_rem(rows), l_out(rows);
            std::vector<double> ref_o(rows * kD), ref_l(rows);

            std::vector<double> k(kSeq * kD), v(kSeq * kD);
            for (auto& x : k) x = nd(rng);
            for (auto& x : v) x = nd(rng);

            for (size_t r = 0; r < rows; ++r) {
                std::vector<double> q(kD);
                for (auto& x : q) x = nd(rng);
                const auto m_all = monolithic_fp64_attn(q, k, v, 0, kSeq, kD, scale);
                const auto m_loc = monolithic_fp64_attn(q, k, v, 0, kSplit, kD, scale);
                const auto m_rem = monolithic_fp64_attn(q, k, v, kSplit, kSeq, kD, scale);
                for (size_t d = 0; d < kD; ++d) {
                    o_loc[r * kD + d] = static_cast<float>(m_loc.o[d]);
                    o_rem[r * kD + d] = static_cast<float>(m_rem.o[d]);
                    ref_o[r * kD + d] = m_all.o[d];
                }
                l_loc[r] = static_cast<float>(m_loc.lse);
                l_rem[r] = static_cast<float>(m_rem.lse);
                ref_l[r] = m_all.lse;
            }

            merge_local_remote_lse_f32(
                o_loc.data(), l_loc.data(), o_rem.data(), l_rem.data(),
                o_out.data(), l_out.data(), rows, kD);

            for (size_t r = 0; r < rows; ++r) {
                CHECK(std::isfinite(l_out[r]));
                g_max_lse_fp64_err = std::max(g_max_lse_fp64_err,
                                              std::fabs(static_cast<double>(l_out[r]) - ref_l[r]));
                for (size_t d = 0; d < kD; ++d) {
                    const float fv = o_out[r * kD + d];
                    CHECK(std::isfinite(fv));
                    g_max_lse_fp64_err = std::max(
                        g_max_lse_fp64_err,
                        std::fabs(static_cast<double>(fv) - ref_o[r * kD + d]));
                }
            }

            // In-place aliasing check (o_out == o_loc, l_out == l_loc).
            std::vector<float> o_ip = o_loc;
            std::vector<float> l_ip = l_loc;
            merge_local_remote_lse_f32(
                o_ip.data(), l_ip.data(), o_rem.data(), l_rem.data(),
                o_ip.data(), l_ip.data(), rows, kD);
            CHECK(o_ip == o_out && l_ip == l_out);
        }
    }

    // Empty local (-inf), empty remote (-inf & -FLT_MAX), both empty, extreme logit scales.
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float flt_min_sent = -3.402823466e+38f;
    std::vector<float> a(kD, 1.5f), b(kD, -2.25f), out(kD, 99.0f);
    float la = 0.0f, lb = 0.0f, lo = 0.0f;

    // Empty local
    la = neg_inf; lb = 3.25f;
    merge_local_remote_lse_f32(nullptr, &la, b.data(), &lb, out.data(), &lo, 1u, kD);
    CHECK(lo == lb && out == b);

    // Empty remote (-inf)
    la = -4.5f; lb = neg_inf;
    merge_local_remote_lse_f32(a.data(), &la, nullptr, &lb, out.data(), &lo, 1u, kD);
    CHECK(lo == la && out == a);

    // Empty remote (gfx906 -FLT_MAX sentinel)
    la = 1234.0f; lb = flt_min_sent;
    merge_local_remote_lse_f32(a.data(), &la, b.data(), &lb, out.data(), &lo, 1u, kD);
    CHECK(lo == la && out == a);

    // Both empty
    la = neg_inf; lb = flt_min_sent;
    merge_local_remote_lse_f32(a.data(), &la, b.data(), &lb, out.data(), &lo, 1u, kD);
    CHECK(lo == neg_inf && out[0] == 0.0f && out[kD - 1] == 0.0f);

        // Extreme logit scales (+10000 and -10000, equal & huge-gap):
        // check relative error on LSE because FP32 ULP at 10000 is 2^-10 = 9.77e-4.
        for (float base : {-10000.0f, -1000.0f, 1000.0f, 10000.0f}) {
            la = base;
            lb = base + 1.0f;
            merge_local_remote_lse_f32(a.data(), &la, b.data(), &lb, out.data(), &lo, 1u, kD);
            const double w_a = std::exp(-1.0);
            const double w_b = 1.0;
            const double exp_o = (w_a * 1.5 + w_b * (-2.25)) / (w_a + w_b);
            const double exp_l = static_cast<double>(base + 1.0f) + std::log(w_a + w_b);
            CHECK(std::isfinite(lo) && std::isfinite(out[0]));
            g_max_lse_fp64_err = std::max(g_max_lse_fp64_err, std::fabs(static_cast<double>(out[0]) - exp_o));
            const double rel_l = std::fabs(static_cast<double>(lo) - exp_l) / std::max(1.0, std::fabs(exp_l));
            CHECK(rel_l < 1.0e-6);
        }
        la = 0.0f; lb = -1000.0f;
        merge_local_remote_lse_f32(a.data(), &la, b.data(), &lb, out.data(), &lo, 1u, kD);
        CHECK(std::isfinite(lo) && std::fabs(out[0] - 1.5f) < 1e-6f && std::fabs(lo) < 1e-6f);

        CHECK(g_max_lse_fp64_err < 1.0e-6);
}

void test_full_loopback_ipc_and_timeout() {
    TempShmSegment seg("loopback");
    CHECK(seg.ptr != nullptr);
    MockSidecar sidecar(seg, 6201031ull);

    std::mt19937 rng(7788u);
    std::normal_distribution<double> nd(0.0, 0.5);
    constexpr size_t kSynthToks = 36u;
    constexpr size_t kLocalEnd = 14u;
    sidecar.synth_toks = kSynthToks;
    sidecar.synth_k.resize(kSynthToks * kHeadDim);
    sidecar.synth_v.resize(kSynthToks * kHeadDim);
    for (auto& x : sidecar.synth_k) x = nd(rng);
    for (auto& x : sidecar.synth_v) x = nd(rng);
    sidecar.start();

    Pro7IpcClient client;
    CHECK(client.connect(seg.fs_path, 2000u));
    CHECK(client.connected());
    CHECK(client.max_tokens() == 6201031ull);
    CHECK(client.k_pro() == 0u);
    CHECK(sidecar.ping_cmds.load() == 1u);

    // 1. Multi-layer byte-exact APPEND_KV (both packed 240 B and strided 256 B EDEN-K4V2).
    for (uint32_t l = 0; l < kDsaLayers; ++l) {
        const uint32_t count = (l == 0u) ? (kMaxAppendChunkTokens + 64u) : 128u;
        const size_t stride = (l & 1u) ? 256u : 240u;
        std::vector<uint8_t> kv(static_cast<size_t>(count) * stride, 0xCCu);
        std::vector<uint8_t> idx(static_cast<size_t>(count) * kIdxI4RowBytes, 0u);
        for (uint32_t t = 0; t < count; ++t) {
            for (size_t b = 0; b < kK4V2RowBytes; ++b) {
                kv[static_cast<size_t>(t) * stride + b] = static_cast<uint8_t>((l * 31u + t * 13u + b) & 0xFFu);
            }
            for (size_t b = 0; b < kIdxI4RowBytes; ++b) {
                idx[static_cast<size_t>(t) * kIdxI4RowBytes + b] = static_cast<uint8_t>((l * 17u + t * 7u + b) & 0xFFu);
            }
        }
        const bool ok_app = client.append_kv_rows(l, 0u, count, kv.data(), idx.data(), stride);
        CHECK(ok_app);
        if (!ok_app) {
            std::fprintf(stderr, "DEBUG append failed l=%u timeouts=%llu bad_cmds=%llu connected=%d\n",
                         l, static_cast<unsigned long long>(client.stats(true).remote_timeouts),
                         static_cast<unsigned long long>(sidecar.bad_cmds.load()),
                         client.connected() ? 1 : 0);
            break;
        }
        {
            std::lock_guard<std::mutex> lk(sidecar.data_mu);
            CHECK(sidecar.past_len[l] == count);
            if (sidecar.kv_store[l].size() >= static_cast<size_t>(count) * kK4V2RowBytes &&
                sidecar.idx_store[l].size() >= static_cast<size_t>(count) * kIdxI4RowBytes) {
                for (uint32_t t : {0u, count / 2u, count - 1u}) {
                    CHECK(std::memcmp(sidecar.kv_store[l].data() + static_cast<size_t>(t) * kK4V2RowBytes,
                                      kv.data() + static_cast<size_t>(t) * stride,
                                      kK4V2RowBytes) == 0);
                    CHECK(std::memcmp(sidecar.idx_store[l].data() + static_cast<size_t>(t) * kIdxI4RowBytes,
                                      idx.data() + static_cast<size_t>(t) * kIdxI4RowBytes,
                                      kIdxI4RowBytes) == 0);
                }
            }
        }
    }
    CHECK(client.stats(true).remote_tokens == kMaxAppendChunkTokens + 64u);

    // 2. ATTEND_REMOTE + exact LSE merge across M=1..4, H=16, D=256 vs monolithic FP64 reference.
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    for (uint32_t M : {1u, 2u, 3u, 4u}) {
        const size_t rows = static_cast<size_t>(M) * kQHeads;
        std::vector<float> q_f32(rows * kHeadDim);
        std::vector<float> q_idx(static_cast<size_t>(M) * kIdxHeads * kIdxDim, 0.25f);
        std::vector<float> w_f32(static_cast<size_t>(M) * kIdxHeads, 1.0f);
        std::vector<float> o_loc(rows * kHeadDim), l_loc(rows);
        std::vector<float> o_rem(rows * kHeadDim), l_rem(rows);
        std::vector<float> o_mrg(rows * kHeadDim), l_mrg(rows);
        std::vector<double> ref_fp64_o(rows * kHeadDim), ref_fp64_l(rows);
        std::vector<double> ref_wire_o(rows * kHeadDim), ref_wire_l(rows);

        for (size_t r = 0; r < rows; ++r) {
            std::vector<double> qd(kHeadDim), qd_wire(kHeadDim);
            for (size_t d = 0; d < kHeadDim; ++d) {
                const float qf = static_cast<float>(nd(rng));
                q_f32[r * kHeadDim + d] = qf;
                qd[d] = static_cast<double>(qf);
                qd_wire[d] = static_cast<double>(pro7_fp16_to_f32(pro7_f32_to_fp16(qf)));
            }
            const auto loc = monolithic_fp64_attn(qd, sidecar.synth_k, sidecar.synth_v, 0, kLocalEnd, kHeadDim, scale);
            const auto all = monolithic_fp64_attn(qd, sidecar.synth_k, sidecar.synth_v, 0, kSynthToks, kHeadDim, scale);
            const auto rem_w = monolithic_fp64_attn(qd_wire, sidecar.synth_k, sidecar.synth_v, kLocalEnd, kSynthToks, kHeadDim, scale);

            for (size_t d = 0; d < kHeadDim; ++d) {
                o_loc[r * kHeadDim + d] = static_cast<float>(loc.o[d]);
                ref_fp64_o[r * kHeadDim + d] = all.o[d];
                const double ow_f16 = static_cast<double>(pro7_fp16_to_f32(pro7_f32_to_fp16(static_cast<float>(rem_w.o[d]))));
                const double wl = std::exp(static_cast<double>(static_cast<float>(loc.lse)) -
                                           std::max(static_cast<double>(static_cast<float>(loc.lse)),
                                                    static_cast<double>(static_cast<float>(rem_w.lse))));
                const double wr = std::exp(static_cast<double>(static_cast<float>(rem_w.lse)) -
                                           std::max(static_cast<double>(static_cast<float>(loc.lse)),
                                                    static_cast<double>(static_cast<float>(rem_w.lse))));
                ref_wire_o[r * kHeadDim + d] = (wl * static_cast<double>(o_loc[r * kHeadDim + d]) + wr * ow_f16) / (wl + wr);
            }
            l_loc[r] = static_cast<float>(loc.lse);
            ref_fp64_l[r] = all.lse;
            const double mm = std::max(static_cast<double>(l_loc[r]), static_cast<double>(static_cast<float>(rem_w.lse)));
            ref_wire_l[r] = mm + std::log(std::exp(static_cast<double>(l_loc[r]) - mm) +
                                          std::exp(static_cast<double>(static_cast<float>(rem_w.lse)) - mm));
        }

        CHECK(client.attend_remote_dsa(
            /*layer=*/M & 7u, M, q_f32.data(), w_f32.data(),
            static_cast<uint32_t>(kSynthToks), o_rem.data(), l_rem.data(),
            q_idx.data(), kDefaultTopK, static_cast<uint32_t>(kLocalEnd)));
        CHECK(sidecar.last_decode_hot_prefix.load() == kLocalEnd);

        merge_local_remote_lse_f32(
            o_loc.data(), l_loc.data(), o_rem.data(), l_rem.data(),
            o_mrg.data(), l_mrg.data(), rows, kHeadDim);

        for (size_t r = 0; r < rows; ++r) {
            CHECK(std::isfinite(l_mrg[r]));
            g_max_loopback_wire_ref_err = std::max(
                g_max_loopback_wire_ref_err,
                std::fabs(static_cast<double>(l_mrg[r]) - ref_wire_l[r]));
            g_max_loopback_fp64_err = std::max(
                g_max_loopback_fp64_err,
                std::fabs(static_cast<double>(l_mrg[r]) - ref_fp64_l[r]));
            for (size_t d = 0; d < kHeadDim; ++d) {
                const float fv = o_mrg[r * kHeadDim + d];
                CHECK(std::isfinite(fv));
                g_max_loopback_wire_ref_err = std::max(
                    g_max_loopback_wire_ref_err,
                    std::fabs(static_cast<double>(fv) - ref_wire_o[r * kHeadDim + d]));
                g_max_loopback_fp64_err = std::max(
                    g_max_loopback_fp64_err,
                    std::fabs(static_cast<double>(fv) - ref_fp64_o[r * kHeadDim + d]));
            }
        }
    }
    CHECK(g_max_loopback_wire_ref_err < 1.0e-6);
    CHECK(g_max_loopback_fp64_err < 2.0e-3); // exact IEEE FP16 wire quantization envelope

    // 3. SA-HCB cycle-span mask overlap fails closed without touching sidecar.
    {
        std::vector<float> q(kQHeads * kHeadDim, 0.1f), w(kIdxHeads, 1.0f);
        std::vector<float> o(kQHeads * kHeadDim, 0.0f), l(kQHeads, 0.0f);
        const uint64_t fb0 = client.stats(true).fallback_count;
        const uint64_t dc0 = sidecar.decode_cmds.load();
        CHECK(!client.attend_remote_dsa(0u, 1u, q.data(), w.data(), 36u, o.data(), l.data(),
                                        nullptr, kDefaultTopK, 14u,
                                        kPro7FlagEden | kPro7FlagBox64, 10, 20));
        CHECK(client.stats(true).fallback_count == fb0 + 1u);
        CHECK(sidecar.decode_cmds.load() == dc0);
        // Non-overlapping mask (completely inside local prefix [0..14)) succeeds.
        CHECK(client.attend_remote_dsa(0u, 1u, q.data(), w.data(), 36u, o.data(), l.data(),
                                       nullptr, kDefaultTopK, 14u,
                                       kPro7FlagEden | kPro7FlagBox64, 2, 12));
    }

    // 4. gfx906 -FLT_MAX empty remote LSE sentinel normalized to -inf and merged cleanly.
    {
        sidecar.return_flt_max_empty_lse.store(true, std::memory_order_release);
        std::vector<float> q(kQHeads * kHeadDim, 0.2f), w(kIdxHeads, 1.0f);
        std::vector<float> o_rem(kQHeads * kHeadDim, 7.0f), l_rem(kQHeads, 7.0f);
        std::vector<float> o_loc(kQHeads * kHeadDim, 3.25f), l_loc(kQHeads, 1.5f);
        CHECK(client.attend_remote_dsa(0u, 1u, q.data(), w.data(), 36u, o_rem.data(), l_rem.data()));
        for (float v : l_rem) CHECK(std::isinf(v) && v < 0.0f);
        merge_local_remote_lse_f32(o_loc.data(), l_loc.data(), o_rem.data(), l_rem.data(),
                                   o_loc.data(), l_loc.data(), kQHeads, kHeadDim);
        CHECK(o_loc[0] == 3.25f && l_loc[0] == 1.5f);
        sidecar.return_flt_max_empty_lse.store(false, std::memory_order_release);
    }

    // 5. TRUNCATE_SEQ + RESET_SEQ.
    CHECK(client.truncate_sequence(1024u));
    CHECK(sidecar.last_reset_past_len.load() == 1024u);
    CHECK(client.stats(true).remote_tokens == 1024u);
    CHECK(client.reset_sequence());
    CHECK(sidecar.last_reset_past_len.load() == 0u);
    CHECK(client.stats(true).remote_tokens == 0u);
    {
        std::lock_guard<std::mutex> lk(sidecar.data_mu);
        CHECK(sidecar.past_len[0] == 0u && sidecar.kv_store[0].empty());
    }

    const auto st_before_hang = client.stats(true);
    g_avg_loopback_rtt_us = st_before_hang.avg_rtt_us;
    CHECK(st_before_hang.remote_calls > 10u);
    CHECK(st_before_hang.remote_timeouts == 0u);
    CHECK(sidecar.bad_cmds.load() == 0u);

    // 6. Simulated sidecar hang -> bounded timeout (20 ms) -> instant fail-closed fallback.
    client.disconnect(false);
    CHECK(client.connect(seg.fs_path, 20u));
    sidecar.hang_mode.store(true, std::memory_order_release);
    {
        std::vector<float> q(kQHeads * kHeadDim, 0.1f), w(kIdxHeads, 1.0f);
        std::vector<float> o(kQHeads * kHeadDim, 0.0f), l(kQHeads, 0.0f);
        const uint64_t fb_pre = client.stats(true).fallback_count;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!client.attend_remote_dsa(0u, 1u, q.data(), w.data(), 36u, o.data(), l.data()));
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(elapsed_ms >= 15 && elapsed_ms < 250);
        CHECK(!client.connected());
        CHECK(client.stats(true).remote_timeouts == 1u);
        CHECK(client.stats(true).fallback_count == fb_pre + 1u);

        // Subsequent call fails closed immediately (< 5 ms, zero deadlock).
        const auto t1 = std::chrono::steady_clock::now();
        CHECK(!client.attend_remote_dsa(0u, 1u, q.data(), w.data(), 36u, o.data(), l.data()));
        const auto fast_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t1).count();
        CHECK(fast_ms < 5);
        CHECK(client.stats(true).fallback_count == fb_pre + 2u);
    }

    sidecar.hang_mode.store(false, std::memory_order_release);
    sidecar.join();
}

} // namespace

int main() {
    test_settings_and_paths();
    test_missing_and_mismatched_fail_closed();
    test_pure_lse_merge_fp64_reference();
    test_full_loopback_ipc_and_timeout();

    std::printf("test_w98_pro7_phase_b_ipc_cpu: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("  lse_merge_max_abs_vs_fp64=%.6e\n", g_max_lse_fp64_err);
    std::printf("  loopback_max_abs_vs_fp16_wire_ref=%.6e\n", g_max_loopback_wire_ref_err);
    std::printf("  loopback_max_abs_vs_fp64=%.6e\n", g_max_loopback_fp64_err);
    std::printf("  loopback_avg_rtt_us=%.2f\n", g_avg_loopback_rtt_us);
    return (g_fail == 0) ? 0 : 1;
}
