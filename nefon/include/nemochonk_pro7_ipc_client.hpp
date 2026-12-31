#pragma once

// ============================================================================
// Radeon Pro VII (gfx906, 16 GiB HBM2) Phase-B Pure C++20 POSIX SHM IPC Client
//
// Zero protocol duplication: includes ../pro7_sidecar/pro7_ipc_protocol.hpp
// directly and statically asserts exact layout/constant parity.
//
// Design (Zoomout Council §4):
//   - Dedicate 100% of Pro VII 16 GiB HBM2 to 6.20M remote DSA-KV (k_pro = 0).
//   - Hard fail-closed on missing shm, magic/ABI mismatch, unready/shutdown,
//     SA-HCB cycle-span mask overlap, timeout, or bad response checksum:
//     NEVER hangs, NEVER crashes megaslot-serve, falls back to local XTX.
//   - Zero heap allocations per RPC when buffers are reused; zero GPU deps.
//   - Compiles cleanly under g++ -std=c++20 -Wall -Wextra -Werror and hipcc.
// ============================================================================

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace hf {
namespace nemochonk {
namespace pro7_ipc {

inline constexpr int effective_min_pos(int setting, int hot, int mirror, int topk) noexcept {
    return setting > 0 ? setting : (hot || mirror ? std::max(hot, mirror) : topk);
}

// Wave-106: prefill stream-upload threshold. An explicit setting wins; -1 (default) follows the decode
// gate, so existing deployments keep uploading from the hot tier / KV mirror boundary.
inline constexpr int effective_stream_min_tokens(int setting, int decode_min_pos) noexcept {
    return setting >= 0 ? setting : decode_min_pos;
}

// Four input cache lines per row. Never copy the 16 padding bytes.
inline void pack_kv256(uint8_t* dst, const uint8_t* src, uint32_t rows) noexcept {
    static_assert(hf::pro7_sidecar::kK4V2RowBytes == 240);
    for (; rows; --rows, dst += 240, src += 256) {
        std::memcpy(dst, src, 64);
        std::memcpy(dst + 64, src + 64, 64);
        std::memcpy(dst + 128, src + 128, 64);
        std::memcpy(dst + 192, src + 192, 48);
    }
}

// ---------------------------------------------------------------------------
// Exact Phase-A Protocol Layout Parity Assertions (Zero Protocol Duplication)
// ---------------------------------------------------------------------------
static_assert(sizeof(hf::pro7_sidecar::Pro7ShmHeader) == 256u &&
              alignof(hf::pro7_sidecar::Pro7ShmHeader) == 64u,
              "Pro7ShmHeader ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::Pro7CmdDesc) == 64u &&
              alignof(hf::pro7_sidecar::Pro7CmdDesc) == 64u &&
              offsetof(hf::pro7_sidecar::Pro7CmdDesc, checksum) == 56u,
              "Pro7CmdDesc ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::Pro7RspDesc) == 64u &&
              alignof(hf::pro7_sidecar::Pro7RspDesc) == 64u &&
              offsetof(hf::pro7_sidecar::Pro7RspDesc, checksum) == 56u,
              "Pro7RspDesc ABI mismatch");
static_assert(sizeof(hf::pro7_sidecar::AppendChunkHdr) == 64u,
              "AppendChunkHdr ABI mismatch");
static_assert(hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset == 0x00005000ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kQoSlotCount == 64ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes == 140ull * 1024ull &&
              (hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes % 64ull) == 0ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabOffset == 0x008C5000ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotCount == 4ull &&
              hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes == 16ull * hf::pro7_sidecar::kMiB,
              "Pro7ShmLayout offset/size mismatch");
static_assert(hf::pro7_sidecar::kDsaLayers == 8u &&
              hf::pro7_sidecar::kQHeads == 16u &&
              hf::pro7_sidecar::kHeadDim == 256u &&
              hf::pro7_sidecar::kIdxHeads == 4u &&
              hf::pro7_sidecar::kIdxDim == 128u &&
              hf::pro7_sidecar::kK4V2RowBytes == 240ull &&
              hf::pro7_sidecar::kIdxI4RowBytes == 72ull &&
              hf::pro7_sidecar::kMaxDecodeM == 8u,
              "Core v7.5-S geometry mismatch");

inline constexpr const char* kDefaultShmName  = "/dev/shm/megaslot_pro7.shm";
inline constexpr uint32_t    kDefaultTimeoutMs = 250u;
inline constexpr uint32_t    kMinTimeoutMs     = 10u;
inline constexpr uint32_t    kMaxTimeoutMs     = 5000u;
inline constexpr float       kEmptyLseSentinel = -1.7e38f; // catches -FLT_MAX (-3.4028235e38f) & -inf
inline constexpr uint32_t    kMaxAppendChunkTokens = 49152u; // 15.34 MiB < 16 MiB slot

// ---------------------------------------------------------------------------
// Stats Snapshot (lock-free read path for /api/stats)
// ---------------------------------------------------------------------------
struct Pro7Stats {
    bool     enabled         = false;
    bool     connected       = false;
    uint64_t remote_tokens   = 0;
    uint64_t remote_calls    = 0;
    uint64_t remote_timeouts = 0;
    uint64_t fallback_count  = 0;
    double   avg_rtt_us      = 0.0;
    uint64_t max_tokens      = 0;
    uint32_t k_pro           = 0;
};

// ---------------------------------------------------------------------------
// Numerically-Stable FlashAttention Log-Sum-Exp (LSE) Merge (FP64 internal)
//   m = max(l_loc, l_rem)
//   w_loc = exp(l_loc - m),  w_rem = exp(l_rem - m)
//   O = (w_loc * O_loc + w_rem * O_rem) / (w_loc + w_rem)
//   lse = m + log(w_loc + w_rem)
// Handles empty partitions (lse == -inf or gfx906 -FLT_MAX sentinel) with
// 0 NaNs and < 1e-6 accuracy vs monolithic FP64 FlashAttention.
// Safe for in-place aliasing (o_out == o_local or o_remote, etc.).
// ---------------------------------------------------------------------------
inline bool is_empty_lse(float lse) noexcept {
    return (!std::isfinite(lse) && lse < 0.0f) || (lse <= kEmptyLseSentinel);
}

inline void merge_local_remote_lse_f32(
    const float* o_local,
    const float* lse_local,
    const float* o_remote,
    const float* lse_remote,
    float*       o_out,
    float*       lse_out,
    size_t       rows,
    size_t       head_dim) noexcept
{
    if (!lse_local || !lse_remote || !o_out || !lse_out || rows == 0u || head_dim == 0u) {
        return;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        const float ll_f = lse_local[r];
        const float lr_f = lse_remote[r];
        const bool loc_empty = is_empty_lse(ll_f) || (o_local == nullptr);
        const bool rem_empty = is_empty_lse(lr_f) || (o_remote == nullptr);
        float* dst = o_out + r * head_dim;

        if (loc_empty && rem_empty) {
            std::fill_n(dst, head_dim, 0.0f);
            lse_out[r] = neg_inf;
            continue;
        }
        if (rem_empty) {
            const float* src = o_local + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = ll_f;
            continue;
        }
        if (loc_empty) {
            const float* src = o_remote + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = lr_f;
            continue;
        }

        const double ll = static_cast<double>(ll_f);
        const double lr = static_cast<double>(lr_f);
        const double m = (ll >= lr) ? ll : lr;
        const double wl = std::exp(ll - m);
        const double wr = std::exp(lr - m);
        const double sum_w = wl + wr;
        const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
        const float* sl = o_local + r * head_dim;
        const float* sr = o_remote + r * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            dst[d] = static_cast<float>(
                (wl * static_cast<double>(sl[d]) + wr * static_cast<double>(sr[d])) * inv_w);
        }
        lse_out[r] = static_cast<float>(m + std::log(sum_w));
    }
}

// ---------------------------------------------------------------------------
// Path Normalization: accepts "/dev/shm/foo.shm", "/foo.shm", or "foo.shm".
// Rejects path traversal ("..").
// ---------------------------------------------------------------------------
inline std::string normalize_shm_path(std::string_view shm_name) {
    if (shm_name.empty()) {
        return std::string(kDefaultShmName);
    }
    if (shm_name.find("..") != std::string_view::npos) {
        return {};
    }
    constexpr std::string_view kDevShm = "/dev/shm/";
    if (shm_name.size() > kDevShm.size() && shm_name.substr(0, kDevShm.size()) == kDevShm) {
        return std::string(shm_name);
    }
    if (shm_name.front() == '/') {
        if (shm_name.size() == 1u) return {};
        // Absolute path under /dev/shm (e.g. "/megaslot_pro7.shm") -> "/dev/shm/megaslot_pro7.shm".
        if (shm_name.find('/', 1u) == std::string_view::npos) {
            return std::string("/dev/shm") + std::string(shm_name);
        }
        return {};
    }
    if (shm_name.find('/') != std::string_view::npos) {
        return {};
    }
    return std::string(kDevShm) + std::string(shm_name);
}

inline uint32_t clamp_timeout_ms(uint32_t ms) noexcept {
    return std::clamp(ms, kMinTimeoutMs, kMaxTimeoutMs);
}

// ---------------------------------------------------------------------------
// Pure C++20 RAII Fail-Closed IPC Client for megaslot-pro7-sidecar
// ---------------------------------------------------------------------------
class Pro7IpcClient {
public:
    Pro7IpcClient() noexcept = default;
    Pro7IpcClient(const Pro7IpcClient&) = delete;
    Pro7IpcClient& operator=(const Pro7IpcClient&) = delete;
    ~Pro7IpcClient() noexcept { disconnect(false); }

    bool connect(std::string_view shm_name, uint32_t timeout_ms = kDefaultTimeoutMs) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        disconnect_locked(false);
        timeout_ms_ = clamp_timeout_ms(timeout_ms);

#if !defined(__linux__)
        (void)shm_name;
        fallback_count_.fetch_add(1u, std::memory_order_relaxed);
        return false;
#else
        const std::string path = normalize_shm_path(shm_name);
        if (path.empty()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const int fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW);
        if (fd < 0) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_size < static_cast<off_t>(hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes)) {
            ::close(fd);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        void* map_p = ::mmap(nullptr, hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes,
                             PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (map_p == MAP_FAILED) {
            ::close(fd);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        auto* base = static_cast<uint8_t*>(map_p);
        auto* hdr = reinterpret_cast<hf::pro7_sidecar::Pro7ShmHeader*>(
            base + hf::pro7_sidecar::Pro7ShmLayout::kHeaderOffset);

        const bool header_ok =
            hdr->magic0 == hf::pro7_sidecar::kShmMagic0 &&
            hdr->magic1 == hf::pro7_sidecar::kShmMagic1 &&
            hdr->abi_ver == hf::pro7_sidecar::kShmAbiVer &&
            hdr->arena_bytes > 0ull &&
            hdr->max_ctx > 0ull &&
            hdr->ready_flag.load(std::memory_order_acquire) != 0u &&
            hdr->shutdown_flag.load(std::memory_order_acquire) == 0u;
        if (!header_ok) {
            ::munmap(map_p, hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes);
            ::close(fd);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        fd_ = fd;
        shm_ptr_ = base;
        shm_bytes_ = hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes;
        hdr_ = hdr;
        cmd_ring_ = reinterpret_cast<hf::pro7_sidecar::Pro7CmdRing*>(
            base + hf::pro7_sidecar::Pro7ShmLayout::kCmdRingOffset);
        rsp_ring_ = reinterpret_cast<hf::pro7_sidecar::Pro7RspRing*>(
            base + hf::pro7_sidecar::Pro7ShmLayout::kRspRingOffset);
        qo_slab_ = base + hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset;
        append_slab_ = base + hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabOffset;

        max_tokens_.store(hdr_->max_ctx, std::memory_order_relaxed);
        arena_bytes_ = hdr_->arena_bytes;
        k_pro_.store(hdr_->k_pro, std::memory_order_relaxed);
        dual_k8v8_ = (hdr_->flags & hf::pro7_sidecar::kPro7FlagDualK8v8) != 0u;
        hdr_->server_pid = static_cast<uint32_t>(::getpid());
        next_seq_ = 1ull;
        qo_slot_ = 0u;
        append_slot_ = 0u;
        layer_past_len_.fill(0u);
        remote_tokens_.store(0u, std::memory_order_relaxed);
        connected_.store(true, std::memory_order_release);

        // Live HELLO/INIT handshake via PingRttBench (64 B payload echo) proving the
        // sidecar SPSC ring + persistent poller respond under the exact ABI.
        const uint64_t qo_off = alloc_qo_slot_locked();
        const uint32_t hello_tag = 0x48454C4Fu ^ static_cast<uint32_t>(::getpid());
        struct alignas(64) HelloPayload {
            uint32_t magic0;
            uint32_t magic1;
            uint32_t abi_ver;
            uint32_t server_pid;
            uint32_t tag;
            uint32_t pad[11];
        } hello{};
        static_assert(sizeof(HelloPayload) == 64u);
        hello.magic0 = hf::pro7_sidecar::kShmMagic0;
        hello.magic1 = hf::pro7_sidecar::kShmMagic1;
        hello.abi_ver = hf::pro7_sidecar::kShmAbiVer;
        hello.server_pid = hdr_->server_pid;
        hello.tag = hello_tag;
        std::memcpy(qo_slab_ + qo_off, &hello, sizeof(hello));

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(sizeof(hello));
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::PingRttBench);
        cmd.flags = hf::pro7_sidecar::kPro7FlagEchoBytes;
        cmd.aux = hello_tag;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, /*count_as_remote_call=*/false) ||
            rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.aux != hello_tag ||
            rsp.payload_bytes != sizeof(hello) ||
            rsp.payload_offset != qo_off ||
            std::memcmp(qo_slab_ + qo_off, &hello, sizeof(hello)) != 0) {
            disconnect_locked(false);
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
#endif
    }

    void disconnect(bool send_shutdown = false) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        disconnect_locked(send_shutdown);
    }

    // Stream spilled EDEN-K4V2 KV (240 B payload, stride 240 or 256 B) + IdxK (72 B) rows
    // into Pro VII's 16 GiB HBM2 (<= max_tokens()). Automatically chunks into <= 16 MiB slots.
    bool append_kv_rows(
        uint32_t       layer,
        uint32_t       start_pos,
        uint32_t       count,
        const uint8_t* kv_k4v2_bytes,
        const uint8_t* idx_k_bytes,
        size_t         kv_row_stride = hf::pro7_sidecar::kK4V2RowBytes) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t max_tok = max_tokens_.load(std::memory_order_relaxed);
        if (layer >= hf::pro7_sidecar::kDsaLayers ||
            count == 0u ||
            !kv_k4v2_bytes || !idx_k_bytes ||
            kv_row_stride < hf::pro7_sidecar::kK4V2RowBytes ||
            static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(count) > max_tok) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        uint32_t off = 0u;
        while (off < count) {
            const uint32_t n_tok = std::min<uint32_t>(count - off, kMaxAppendChunkTokens);
            const uint64_t payload_bytes =
                hf::pro7_sidecar::append_payload_bytes(n_tok, 0u, dual_k8v8_);
            if (payload_bytes > hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }

            const uint64_t slot_off = alloc_append_slot_locked();
            uint8_t* pay = append_slab_ + slot_off;
            hf::pro7_sidecar::AppendChunkHdr hdr{};
            hdr.n_tok = n_tok;
            hdr.n_skv = 0u;
            std::memcpy(pay, &hdr, sizeof(hdr));

            const uint64_t k4v2_sz =
                hf::pro7_sidecar::align_up_u64(uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes, 64ull);
            const uint64_t idx_sz =
                hf::pro7_sidecar::align_up_u64(uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes, 64ull);
            const uint64_t pin_sz =
                hf::pro7_sidecar::align_up_u64((uint64_t{n_tok} + 7ull) / 8ull, 64ull);

            uint8_t* dst_kv = pay + sizeof(hdr);
            uint8_t* dst_idx = dst_kv + k4v2_sz;
            uint8_t* dst_pin = dst_idx + idx_sz;

            const uint8_t* src_kv = kv_k4v2_bytes + static_cast<size_t>(off) * kv_row_stride;
            if (kv_row_stride == hf::pro7_sidecar::kK4V2RowBytes) {
                std::memcpy(dst_kv, src_kv, static_cast<size_t>(n_tok) * hf::pro7_sidecar::kK4V2RowBytes);
            } else if (kv_row_stride == 256) {
                pack_kv256(dst_kv, src_kv, n_tok);
            } else {
                for (uint32_t i = 0; i < n_tok; ++i) {
                    std::memcpy(dst_kv + static_cast<size_t>(i) * hf::pro7_sidecar::kK4V2RowBytes,
                                src_kv + static_cast<size_t>(i) * kv_row_stride,
                                hf::pro7_sidecar::kK4V2RowBytes);
                }
            }
            if (k4v2_sz > uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes) {
                std::memset(dst_kv + uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes, 0,
                            static_cast<size_t>(k4v2_sz - uint64_t{n_tok} * hf::pro7_sidecar::kK4V2RowBytes));
            }

            const uint8_t* src_idx = idx_k_bytes + static_cast<size_t>(off) * hf::pro7_sidecar::kIdxI4RowBytes;
            std::memcpy(dst_idx, src_idx, static_cast<size_t>(n_tok) * hf::pro7_sidecar::kIdxI4RowBytes);
            if (idx_sz > uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes) {
                std::memset(dst_idx + uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes, 0,
                            static_cast<size_t>(idx_sz - uint64_t{n_tok} * hf::pro7_sidecar::kIdxI4RowBytes));
            }
            std::memset(dst_pin, 0, static_cast<size_t>(pin_sz));

            hf::pro7_sidecar::Pro7CmdDesc cmd{};
            cmd.seq = next_seq_++;
            cmd.payload_offset = slot_off;
            cmd.payload_bytes = static_cast<uint32_t>(payload_bytes);
            cmd.layer = layer;
            cmd.step = ++step_counter_;
            cmd.n_tokens = n_tok;
            cmd.past_len = start_pos + off;
            cmd.flags = dual_k8v8_ ? hf::pro7_sidecar::kPro7FlagDualK8v8 : 0u;
            cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk);
            cmd.aux = 0u;
            cmd.ts_host_ns = now_mono_ns();
            hf::pro7_sidecar::sign_cmd(cmd);

            hf::pro7_sidecar::Pro7RspDesc rsp{};
            if (!send_and_wait_locked(cmd, rsp, /*count_as_remote_call=*/true) ||
                rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            const uint32_t end_pos = start_pos + off + n_tok;
            if (end_pos > layer_past_len_[layer]) {
                layer_past_len_[layer] = end_pos;
            }
            update_remote_tokens_locked();
            off += n_tok;
        }
        return true;
    }

    // Dispatch remote HBM2 DSA scoring + sparse attention over [hot_prefix_end .. max_pos)
    // and unpack exact (O_remote[M, 16, 256], lse_remote[M, 16]) in FP32.
    // Fails closed (returns false, increments fallback_count) if disconnected, timed out,
    // malformed response, or if an armed SA-HCB cycle-span mask overlaps the remote range.
    bool attend_remote_dsa(
        uint32_t     layer,
        uint32_t     M,
        const float* query_f32,
        const float* weights_f32,
        uint32_t     max_pos,
        float*       out_o_f32,
        float*       out_lse_f32,
        const float* query_idx_f32 = nullptr,
        uint32_t     topk = hf::pro7_sidecar::kDefaultTopK,
        uint32_t     hot_prefix_end = 0u,
        uint32_t     flags = hf::pro7_sidecar::kPro7FlagEden | hf::pro7_sidecar::kPro7FlagBox64,
        int32_t      cycle_mask_lo = -1,
        int32_t      cycle_mask_hi = -1) noexcept
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t max_tok = max_tokens_.load(std::memory_order_relaxed);
        if (layer >= hf::pro7_sidecar::kDsaLayers ||
            M == 0u || M > hf::pro7_sidecar::kMaxDecodeM ||
            !query_f32 || !weights_f32 || !out_o_f32 || !out_lse_f32 ||
            max_pos > max_tok || hot_prefix_end > max_pos ||
            ((flags & hf::pro7_sidecar::kPro7FlagCausal) &&
             (max_pos < M || hot_prefix_end > max_pos - M)) ||
            topk == 0u || topk > hf::pro7_sidecar::kMaxTopK) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        // Preserve SA-HCB cycle-span mask strictly: fail closed whenever an armed mask
        // overlaps [hot_prefix_end, max_pos), because Phase-A 64 B Pro7CmdDesc carries
        // no mask range field.
        if (cycle_mask_lo >= 0 && cycle_mask_hi > cycle_mask_lo) {
            const uint64_t m_lo = static_cast<uint64_t>(cycle_mask_lo);
            const uint64_t m_hi = static_cast<uint64_t>(cycle_mask_hi);
            if (m_lo < static_cast<uint64_t>(max_pos) && m_hi > static_cast<uint64_t>(hot_prefix_end)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }

        const size_t q_attn_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
        const size_t lse_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kQHeads;
        if (max_pos <= hot_prefix_end) {
            std::fill_n(out_o_f32, q_attn_elems, 0.0f);
            std::fill_n(out_lse_f32, lse_elems, -std::numeric_limits<float>::infinity());
            return true;
        }

        const uint64_t req_bytes = hf::pro7_sidecar::decode_req_bytes(M);
        const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(M);
        if (req_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes ||
            rsp_bytes > hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t qo_off = alloc_qo_slot_locked();
        uint8_t* req_ptr = qo_slab_ + qo_off;
        uint8_t* dst_qa = req_ptr;
        uint8_t* dst_qi = dst_qa + hf::pro7_sidecar::decode_q_attn_bytes(M);
        uint8_t* dst_wp = dst_qi + hf::pro7_sidecar::decode_q_idx_bytes(M);

        for (size_t i = 0; i < q_attn_elems; ++i) {
            const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(query_f32[i]);
            std::memcpy(dst_qa + i * sizeof(uint16_t), &h, sizeof(uint16_t));
        }

        const size_t q_idx_elems = static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
        if (query_idx_f32) {
            for (size_t i = 0; i < q_idx_elems; ++i) {
                const uint16_t h = hf::pro7_sidecar::pro7_f32_to_fp16(query_idx_f32[i]);
                std::memcpy(dst_qi + i * sizeof(uint16_t), &h, sizeof(uint16_t));
            }
        } else {
            std::memset(dst_qi, 0, q_idx_elems * sizeof(uint16_t));
        }
        std::memcpy(dst_wp, weights_f32, static_cast<size_t>(M) * hf::pro7_sidecar::kIdxHeads * sizeof(float));

        uint32_t eff_flags = flags & ~hf::pro7_sidecar::kPro7FlagDualK8v8;
        if (hot_prefix_end > 0u) {
            eff_flags |= hf::pro7_sidecar::kPro7FlagHotPrefix;
        } else {
            eff_flags &= ~hf::pro7_sidecar::kPro7FlagHotPrefix;
        }

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = qo_off;
        cmd.payload_bytes = static_cast<uint32_t>(req_bytes);
        cmd.layer = layer;
        cmd.step = ++step_counter_;
        cmd.n_tokens = M;
        // API takes the exclusive visible end. Track A causal descriptors take the base.
        cmd.past_len = (eff_flags & hf::pro7_sidecar::kPro7FlagCausal) ? max_pos - M : max_pos;
        cmd.flags = eff_flags;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::DsaDecodeStep);
        cmd.topk = static_cast<uint16_t>(topk);
        cmd.aux = hot_prefix_end;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, /*count_as_remote_call=*/true) ||
            rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok) ||
            rsp.payload_bytes != static_cast<uint32_t>(rsp_bytes) ||
            rsp.payload_offset != qo_off) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint8_t* rsp_ptr = qo_slab_ + qo_off;
        const uint8_t* src_o = rsp_ptr;
        const uint8_t* src_lse = rsp_ptr + hf::pro7_sidecar::decode_attn_out_bytes(M);

        // Validate LSE before mutating caller output buffers (fail closed on NaN/+inf).
        std::array<float, hf::pro7_sidecar::kMaxDecodeM * hf::pro7_sidecar::kQHeads> tmp_lse{};
        for (size_t i = 0; i < lse_elems; ++i) {
            float v = 0.0f;
            std::memcpy(&v, src_lse + i * sizeof(float), sizeof(float));
            if (std::isnan(v) || (!std::isfinite(v) && v > 0.0f)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            tmp_lse[i] = is_empty_lse(v) ? -std::numeric_limits<float>::infinity() : v;
        }

        for (size_t i = 0; i < q_attn_elems; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, src_o + i * sizeof(uint16_t), sizeof(uint16_t));
            const float f = hf::pro7_sidecar::pro7_fp16_to_f32(h);
            if (!std::isfinite(f)) {
                fallback_count_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            out_o_f32[i] = f;
        }
        std::memcpy(out_lse_f32, tmp_lse.data(), lse_elems * sizeof(float));
        return true;
    }

    bool reset_sequence() noexcept {
        return truncate_sequence(0u);
    }

    bool truncate_sequence(uint32_t new_pos) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!check_alive_locked()) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t max_tok = max_tokens_.load(std::memory_order_relaxed);
        const uint32_t clamped = (new_pos <= max_tok) ? new_pos : static_cast<uint32_t>(max_tok);

        hf::pro7_sidecar::Pro7CmdDesc cmd{};
        cmd.seq = next_seq_++;
        cmd.payload_offset = 0ull;
        cmd.payload_bytes = 0u;
        cmd.layer = hf::pro7_sidecar::kLayerAll;
        cmd.step = ++step_counter_;
        cmd.n_tokens = 0u;
        cmd.past_len = clamped;
        cmd.flags = 0u;
        cmd.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::ResetSeq);
        cmd.aux = 0u;
        cmd.ts_host_ns = now_mono_ns();
        hf::pro7_sidecar::sign_cmd(cmd);

        hf::pro7_sidecar::Pro7RspDesc rsp{};
        if (!send_and_wait_locked(cmd, rsp, /*count_as_remote_call=*/true) ||
            rsp.status != static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok)) {
            fallback_count_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (uint32_t& lp : layer_past_len_) {
            lp = (clamped == 0u) ? 0u : std::min(lp, clamped);
        }
        update_remote_tokens_locked();
        return true;
    }

    bool connected() const noexcept { return connected_.load(std::memory_order_acquire); }
    uint64_t max_tokens() const noexcept { return max_tokens_.load(std::memory_order_relaxed); }
    uint32_t k_pro() const noexcept { return k_pro_.load(std::memory_order_relaxed); }
    bool dual_k8v8() const noexcept { return dual_k8v8_; }
    uint32_t timeout_ms() const noexcept { return timeout_ms_; }

    Pro7Stats stats(bool enabled) const noexcept {
        Pro7Stats s{};
        s.enabled = enabled;
        s.connected = connected_.load(std::memory_order_acquire);
        s.remote_tokens = remote_tokens_.load(std::memory_order_relaxed);
        const uint64_t calls = remote_calls_.load(std::memory_order_relaxed);
        s.remote_calls = calls;
        s.remote_timeouts = remote_timeouts_.load(std::memory_order_relaxed);
        s.fallback_count = fallback_count_.load(std::memory_order_relaxed);
        const uint64_t sum_ns = sum_rtt_ns_.load(std::memory_order_relaxed);
        s.avg_rtt_us = (calls > 0u) ? (static_cast<double>(sum_ns) * 1.0e-3 / static_cast<double>(calls)) : 0.0;
        s.max_tokens = max_tokens_.load(std::memory_order_relaxed);
        s.k_pro = k_pro_.load(std::memory_order_relaxed);
        return s;
    }

    void record_fallback() noexcept {
        fallback_count_.fetch_add(1u, std::memory_order_relaxed);
    }

private:
    static inline void cpu_pause() noexcept {
#if defined(__x86_64__)
        _mm_pause();
#endif
    }

    static inline uint64_t now_mono_ns() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    bool check_alive_locked() noexcept {
        if (!connected_.load(std::memory_order_acquire) || !hdr_ || !cmd_ring_ || !rsp_ring_) {
            return false;
        }
        if (hdr_->ready_flag.load(std::memory_order_acquire) == 0u ||
            hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u) {
            disconnect_locked(false);
            return false;
        }
        return true;
    }

    uint64_t alloc_qo_slot_locked() noexcept {
        const uint64_t slot = qo_slot_;
        qo_slot_ = (qo_slot_ + 1u) % hf::pro7_sidecar::Pro7ShmLayout::kQoSlotCount;
        return slot * hf::pro7_sidecar::Pro7ShmLayout::kQoSlotBytes;
    }

    uint64_t alloc_append_slot_locked() noexcept {
        const uint64_t slot = append_slot_;
        append_slot_ = (append_slot_ + 1u) % hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotCount;
        return slot * hf::pro7_sidecar::Pro7ShmLayout::kAppendSlotBytes;
    }

    void update_remote_tokens_locked() noexcept {
        uint32_t hi = 0u;
        for (uint32_t lp : layer_past_len_) hi = std::max(hi, lp);
        remote_tokens_.store(hi, std::memory_order_relaxed);
    }

    bool send_and_wait_locked(
        const hf::pro7_sidecar::Pro7CmdDesc& cmd,
        hf::pro7_sidecar::Pro7RspDesc&       rsp_out,
        bool                                 count_as_remote_call) noexcept
    {
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::milliseconds(timeout_ms_);

        while (!cmd_ring_->try_push(cmd)) {
            if (hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u ||
                hdr_->ready_flag.load(std::memory_order_acquire) == 0u) {
                disconnect_locked(false);
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                remote_timeouts_.fetch_add(1u, std::memory_order_relaxed);
                disconnect_locked(false); // fail closed: subsequent calls skip waiting
                return false;
            }
            cpu_pause();
        }

        while (true) {
            hf::pro7_sidecar::Pro7RspDesc r{};
            if (rsp_ring_->try_pop(r)) {
                // AppendKvChunk echoes cmd.payload_offset inside append_slab (64 MiB) with payload_bytes == 0,
                // whereas all other opcodes reference qo_slab (8.75 MiB). Validate against the matching slab!
                const bool is_append =
                    (cmd.opcode == static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::AppendKvChunk));
                const uint64_t rsp_slab_bytes = is_append
                    ? hf::pro7_sidecar::Pro7ShmLayout::kAppendSlabBytes
                    : hf::pro7_sidecar::Pro7ShmLayout::kQoSlabBytes;
                if (!hf::pro7_sidecar::validate_rsp(r, rsp_slab_bytes) ||
                    (is_append && r.payload_bytes != 0u)) {
                    disconnect_locked(false);
                    return false;
                }
                if (r.seq < cmd.seq) {
                    continue; // discard stale response from earlier timed-out op
                }
                if (r.seq != cmd.seq) {
                    disconnect_locked(false);
                    return false;
                }
                const auto t1 = std::chrono::steady_clock::now();
                if (count_as_remote_call) {
                    const uint64_t ns = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                    sum_rtt_ns_.fetch_add(ns, std::memory_order_relaxed);
                    remote_calls_.fetch_add(1u, std::memory_order_relaxed);
                }
                rsp_out = r;
                return true;
            }
            if (hdr_->shutdown_flag.load(std::memory_order_acquire) != 0u ||
                hdr_->ready_flag.load(std::memory_order_acquire) == 0u) {
                disconnect_locked(false);
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                remote_timeouts_.fetch_add(1u, std::memory_order_relaxed);
                disconnect_locked(false); // fail closed: instant fallback on future steps
                return false;
            }
            cpu_pause();
        }
    }

    void disconnect_locked(bool send_shutdown) noexcept {
#if defined(__linux__)
        if (send_shutdown && connected_.load(std::memory_order_relaxed) && cmd_ring_ && hdr_) {
            hf::pro7_sidecar::Pro7CmdDesc stop{};
            stop.seq = next_seq_++;
            stop.layer = hf::pro7_sidecar::kLayerAll;
            stop.opcode = static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::Shutdown);
            stop.ts_host_ns = now_mono_ns();
            hf::pro7_sidecar::sign_cmd(stop);
            (void)cmd_ring_->try_push(stop);
        }
        if (shm_ptr_) {
            ::munmap(shm_ptr_, shm_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
#else
        (void)send_shutdown;
#endif
        connected_.store(false, std::memory_order_release);
        fd_ = -1;
        shm_ptr_ = nullptr;
        shm_bytes_ = 0u;
        hdr_ = nullptr;
        cmd_ring_ = nullptr;
        rsp_ring_ = nullptr;
        qo_slab_ = nullptr;
        append_slab_ = nullptr;
        arena_bytes_ = 0ull;
        dual_k8v8_ = false;
        layer_past_len_.fill(0u);
    }

    mutable std::mutex mu_;
    std::atomic<bool>     connected_{false};
    std::atomic<uint64_t> max_tokens_{0};
    std::atomic<uint32_t> k_pro_{0};
    std::atomic<uint64_t> remote_tokens_{0};
    std::atomic<uint64_t> remote_calls_{0};
    std::atomic<uint64_t> remote_timeouts_{0};
    std::atomic<uint64_t> fallback_count_{0};
    std::atomic<uint64_t> sum_rtt_ns_{0};

    int                                         fd_ = -1;
    uint8_t*                                    shm_ptr_ = nullptr;
    size_t                                      shm_bytes_ = 0u;
    hf::pro7_sidecar::Pro7ShmHeader*            hdr_ = nullptr;
    hf::pro7_sidecar::Pro7CmdRing*              cmd_ring_ = nullptr;
    hf::pro7_sidecar::Pro7RspRing*              rsp_ring_ = nullptr;
    uint8_t*                                    qo_slab_ = nullptr;
    uint8_t*                                    append_slab_ = nullptr;
    uint64_t                                    arena_bytes_ = 0ull;
    bool                                        dual_k8v8_ = false;
    uint32_t                                    timeout_ms_ = kDefaultTimeoutMs;
    uint64_t                                    next_seq_ = 1ull;
    uint32_t                                    step_counter_ = 0u;
    uint64_t                                    qo_slot_ = 0u;
    uint64_t                                    append_slot_ = 0u;
    std::array<uint32_t, hf::pro7_sidecar::kDsaLayers> layer_past_len_{};
};

} // namespace pro7_ipc
} // namespace nemochonk
} // namespace hf
