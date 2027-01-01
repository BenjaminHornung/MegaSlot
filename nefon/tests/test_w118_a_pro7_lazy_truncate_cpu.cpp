// ============================================================================
// Wave-118-A: Lazy / Piggybacked Truncate Folding (NEFON_PRO7_LAZY_TRUNCATE) — CPU proof (0% GPU)
//
// Two identical Pro7IpcClient rigs drive two reference mock sidecars over real POSIX /dev/shm
// SPSC rings with the production 64 B descriptors:
//   E = eager  (09312ee semantics: blocking ResetSeq on every rollback)
//   L = lazy   (truncate_*_lazy: deferred, folded into the next contiguous AppendKvChunk)
// The mock models the gfx906 kernel state that reads can observe, 1:1 with
// pro7_dsa_kernels_gfx906.cu: per-row KV/Idx bytes, ResetSeq (slot/layer/kSlotAll/kLayerAll,
// stash gen/m reset, Box64 meta zeroing from (tok_base + past) >> 6), AppendKvChunk (Mutable
// OR on touched blocks, full-block rebuild), top-K stash generations (gen 0 skip), ROLM/LEND
// gen_miss/m_miss -> OverflowFallback, ConfigureSlots partition reset.
// Every read returns a digest over the visible KV rows AND the Box64 validity/content of every
// block intersecting [0, vis), which is stricter than what any gfx906 consumer reads.
//
// Proves: exact op-by-op output parity E vs L across single/double/triple reject-rewinds,
// B=4 multi-slot isolation, ROLM/LEND flush, standalone reads, eager-reset interplay, gap
// appends, randomized engine-realistic fuzz; final readable-state parity; default-OFF wire
// invariance (identical descriptor stream); negative control (naive "skip the truncate"
// is detected by the digest).
// ============================================================================

#include "nemochonk_pro7_ipc_client.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

using namespace hf::pro7_sidecar;
namespace ipc = hf::nemochonk::pro7_ipc;

namespace {

int g_pass = 0;
int g_fail = 0;
void check(bool c, const char* msg, int line) {
    if (c) { ++g_pass; return; }
    ++g_fail;
    if (g_fail <= 40) std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
}
#define CHECK(x) check((x), #x, __LINE__)

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

constexpr uint32_t kL = kDsaLayers;
constexpr uint32_t kS = kMaxPro7Slots;
constexpr uint32_t kCaps = kPro7CapMultiSlot | kPro7CapRolmR2 | kPro7CapPrefillOffload;
constexpr uint64_t kInvalidBlk = 0xDEADBEEFCAFEF00Dull;

struct DescRec {
    uint16_t opcode; uint32_t layer; uint32_t past_len; uint32_t n_tokens; uint32_t flags; uint32_t aux;
    bool operator==(const DescRec& o) const {
        return opcode == o.opcode && layer == o.layer && past_len == o.past_len &&
               n_tokens == o.n_tokens && flags == o.flags && aux == o.aux;
    }
};

// ---------------------------------------------------------------------------
// Reference mock sidecar (kernel-faithful observable state)
// ---------------------------------------------------------------------------
class MockSidecar {
public:
    struct Meta { bool built = false; bool mut = false; uint64_t h = 0; };

    explicit MockSidecar(uint64_t max_ctx, const char* tag) : max_ctx_(max_ctx) {
        path_ = std::string("/dev/shm/megaslot_w118a_") + tag + "_" + std::to_string(::getpid()) + ".shm";
        fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        if (fd_ < 0 || ::ftruncate(fd_, static_cast<off_t>(Pro7ShmLayout::kTotalBytes)) != 0) { ok_ = false; return; }
        void* p = ::mmap(nullptr, Pro7ShmLayout::kTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) { ok_ = false; return; }
        base_ = static_cast<uint8_t*>(p);
        std::memset(base_ + Pro7ShmLayout::kHeaderOffset, 0, sizeof(Pro7ShmHeader));
        hdr_ = new (base_ + Pro7ShmLayout::kHeaderOffset) Pro7ShmHeader{};
        cmd_ = Pro7CmdRing::init_in_place(base_ + Pro7ShmLayout::kCmdRingOffset, Pro7ShmLayout::kCmdRingRegion);
        rsp_ = Pro7RspRing::init_in_place(base_ + Pro7ShmLayout::kRspRingOffset, Pro7ShmLayout::kRspRingRegion);
        qo_ = base_ + Pro7ShmLayout::kQoSlabOffset;
        app_ = base_ + Pro7ShmLayout::kAppendSlabOffset;
        hdr_->magic0 = kShmMagic0;
        hdr_->magic1 = kShmMagic1;
        hdr_->abi_ver = kShmAbiVer;
        hdr_->flags = kCaps;
        hdr_->arena_bytes = kArenaBytes;
        hdr_->max_ctx = max_ctx_;
        for (uint32_t l = 0; l < kL; ++l) {
            rows_[l].assign(max_ctx_, 0ull);
            meta_[l].assign((max_ctx_ + 63u) / 64u, Meta{});
        }
        stride_ = max_ctx_;
        hdr_->ready_flag.store(1u, std::memory_order_release);
        hdr_->shutdown_flag.store(0u, std::memory_order_release);
        th_ = std::thread([this] { loop(); });
    }
    ~MockSidecar() {
        stop_.store(true, std::memory_order_release);
        if (th_.joinable()) th_.join();
        if (base_) ::munmap(base_, Pro7ShmLayout::kTotalBytes);
        if (fd_ >= 0) ::close(fd_);
        ::unlink(path_.c_str());
    }
    bool ok() const { return ok_; }
    const std::string& path() const { return path_; }

    // --- state inspection (client is synchronous: call only between client RPCs) ---
    std::mutex mu;
    uint32_t n_slots() { std::lock_guard<std::mutex> g(mu); return n_slots_; }
    uint64_t stride() { std::lock_guard<std::mutex> g(mu); return stride_; }
    uint64_t row(uint32_t l, uint64_t phys) { std::lock_guard<std::mutex> g(mu); return rows_[l][phys]; }
    uint64_t blk_proj(uint32_t l, uint64_t b) {
        std::lock_guard<std::mutex> g(mu);
        const Meta& m = meta_[l][b];
        return (m.built && !m.mut) ? m.h : kInvalidBlk;
    }
    uint32_t stash_gen(uint32_t s, uint32_t l) { std::lock_guard<std::mutex> g(mu); return sgen_[s][l]; }
    uint32_t stash_m(uint32_t s, uint32_t l) { std::lock_guard<std::mutex> g(mu); return sm_[s][l]; }
    uint64_t stash_dig(uint32_t s, uint32_t l) { std::lock_guard<std::mutex> g(mu); return sdig_[s][l]; }
    uint64_t reset_rpcs() { std::lock_guard<std::mutex> g(mu); return n_reset_; }
    uint64_t total_rpcs() { std::lock_guard<std::mutex> g(mu); return n_total_; }
    std::vector<DescRec> log() { std::lock_guard<std::mutex> g(mu); return log_; }
    void clear_log() { std::lock_guard<std::mutex> g(mu); log_.clear(); }

private:
    uint64_t max_ctx_;
    bool ok_ = true;
    std::string path_;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    Pro7ShmHeader* hdr_ = nullptr;
    Pro7CmdRing* cmd_ = nullptr;
    Pro7RspRing* rsp_ = nullptr;
    uint8_t* qo_ = nullptr;
    uint8_t* app_ = nullptr;
    std::thread th_;
    std::atomic<bool> stop_{false};

    uint32_t n_slots_ = 1u;
    uint64_t stride_ = 0u;
    std::array<std::vector<uint64_t>, kL> rows_;
    std::array<std::vector<Meta>, kL> meta_;
    uint32_t sgen_[kS][kL] = {};
    uint32_t sm_[kS][kL] = {};
    uint64_t sdig_[kS][kL] = {};
    uint64_t n_reset_ = 0, n_total_ = 0;
    std::vector<DescRec> log_;

    uint64_t digest(uint32_t s, uint32_t l, uint32_t vis, uint32_t hot) const {
        const uint64_t tb = uint64_t{s} * stride_;
        uint64_t h = mix64((uint64_t{s} << 40) ^ (uint64_t{l} << 32) ^ vis ^ (uint64_t{hot} << 20));
        for (uint64_t t = hot; t < vis; ++t) h = mix64(h ^ rows_[l][tb + t]);
        const uint64_t b_end = (tb + vis + 63u) / 64u;
        for (uint64_t b = tb / 64u; b < b_end && b < meta_[l].size(); ++b) {
            const Meta& m = meta_[l][b];
            h = mix64(h ^ ((m.built && !m.mut) ? m.h : kInvalidBlk) ^ (b << 1));
        }
        return h;
    }
    void write_out(uint64_t off, uint32_t M, const uint64_t* digs) {
        std::memset(qo_ + off, 0, static_cast<size_t>(decode_attn_out_bytes(M)));
        float* lse = reinterpret_cast<float*>(qo_ + off + decode_attn_out_bytes(M));
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < kQHeads; ++i) {
                lse[m * kQHeads + i] = static_cast<float>((digs[m] >> (4u * i)) & 0xFull);
            }
        }
    }
    void bump_stash(uint32_t s, uint32_t l, uint32_t M, uint64_t dig, Pro7RspDesc& r) {
        uint32_t ng = sgen_[s][l] + 1u;
        if (ng == 0u) ng = 1u;
        sgen_[s][l] = ng;
        sm_[s][l] = M;
        sdig_[s][l] = dig;
        r.reserved = ng;
    }

    void handle(const Pro7CmdDesc& c, Pro7RspDesc& r) {
        std::lock_guard<std::mutex> g(mu);
        ++n_total_;
        log_.push_back(DescRec{c.opcode, c.layer, c.past_len, c.n_tokens, c.flags, c.aux});
        const auto op = static_cast<Pro7Opcode>(c.opcode);
        r.status = static_cast<uint32_t>(Pro7Status::Ok);
        if (!validate_cmd(c, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes,
                          max_ctx_, n_slots_, stride_, kCaps)) {
            r.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            return;
        }
        const bool multi = (c.flags & kPro7FlagMultiSlot) != 0u;
        const uint32_t lay = multi ? unpack_layer(c.layer) : c.layer;
        const uint32_t slot = unpack_slot(c.layer, c.flags);
        switch (op) {
        case Pro7Opcode::PingRttBench:
            r.payload_bytes = c.payload_bytes;
            r.aux = c.aux;
            return;
        case Pro7Opcode::ConfigureSlots: {
            const auto plan = Pro7SlotPartitionPlan::build(max_ctx_, c.n_tokens);
            n_slots_ = plan.num_slots;
            stride_ = plan.slot_stride;
            for (uint32_t l = 0; l < kL; ++l) std::fill(meta_[l].begin(), meta_[l].end(), Meta{});
            std::memset(sgen_, 0, sizeof(sgen_));
            std::memset(sm_, 0, sizeof(sm_));
            r.aux = static_cast<uint32_t>(plan.slot_stride);
            return;
        }
        case Pro7Opcode::ResetSeq: {
            ++n_reset_;
            const uint32_t past = c.past_len;
            const uint32_t reset_slot = multi ? slot : ((n_slots_ == 1u) ? 0u : kSlotAll);
            if ((lay >= kL && lay != kLayerAll) || (reset_slot >= n_slots_ && reset_slot != kSlotAll) ||
                past > stride_) {
                r.status = static_cast<uint32_t>(Pro7Status::BadDesc);
                return;
            }
            const uint32_t l0 = (lay == kLayerAll) ? 0u : lay, l1 = (lay == kLayerAll) ? kL : lay + 1u;
            const uint32_t s0 = (reset_slot == kSlotAll) ? 0u : reset_slot;
            const uint32_t s1 = (reset_slot == kSlotAll) ? n_slots_ : reset_slot + 1u;
            for (uint32_t s = s0; s < s1; ++s) {
                for (uint32_t l = l0; l < l1; ++l) {
                    sgen_[s][l] = 0u;
                    sm_[s][l] = 0u;
                    const uint64_t tb = uint64_t{s} * stride_;
                    const uint64_t b0 = (tb + past) >> 6;
                    const uint64_t b1 = (n_slots_ == 1u) ? meta_[l].size()
                                                          : std::min<uint64_t>(meta_[l].size(), (tb + stride_) >> 6);
                    for (uint64_t b = b0; b < b1; ++b) meta_[l][b] = Meta{};
                }
            }
            r.aux = past;
            return;
        }
        case Pro7Opcode::AppendKvChunk: {
            const uint8_t* pay = app_ + c.payload_offset;
            AppendChunkHdr ah{};
            std::memcpy(&ah, pay, sizeof(ah));
            const uint32_t n = ah.n_tok;
            const uint64_t tb = uint64_t{slot} * stride_;
            const uint64_t phys = tb + c.past_len;
            if (n != c.n_tokens || slot >= n_slots_ || uint64_t{c.past_len} + n > stride_ || phys + n > max_ctx_) {
                r.status = static_cast<uint32_t>(Pro7Status::OobSeq);
                return;
            }
            const uint64_t k_sz = align_up_u64(uint64_t{n} * kK4V2RowBytes, 64ull);
            const uint8_t* kv = pay + sizeof(AppendChunkHdr);
            const uint8_t* ix = kv + k_sz;
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t h = 0x51u;
                for (uint32_t b = 0; b < kK4V2RowBytes; b += 8) {
                    uint64_t w = 0; std::memcpy(&w, kv + uint64_t{i} * kK4V2RowBytes + b, 8); h = mix64(h ^ w);
                }
                for (uint32_t b = 0; b < kIdxI4RowBytes; b += 8) {
                    uint64_t w = 0; std::memcpy(&w, ix + uint64_t{i} * kIdxI4RowBytes + b, 8); h = mix64(h ^ w);
                }
                rows_[lay][phys + i] = h;
            }
            if (n > 0u) {
                const uint64_t b0 = phys >> 6, b1 = (phys + n - 1u) >> 6;
                for (uint64_t b = b0; b <= b1 && b < meta_[lay].size(); ++b) meta_[lay][b].mut = true;
                const uint64_t bfe = (phys + n) >> 6;
                for (uint64_t b = b0; b < bfe && b < meta_[lay].size(); ++b) {
                    uint64_t h = mix64(0xB0Bu ^ b);
                    for (uint64_t t = b * 64u; t < b * 64u + 64u; ++t) h = mix64(h ^ rows_[lay][t]);
                    meta_[lay][b] = Meta{true, false, h};
                }
            }
            return;
        }
        case Pro7Opcode::DsaDecodeStep:
        case Pro7Opcode::DsaPrefillChunk: {
            const uint32_t M = c.n_tokens;
            const bool causal = (c.flags & kPro7FlagCausal) != 0u;
            const uint32_t hot = ((c.flags & kPro7FlagHotPrefix) != 0u) ? c.aux : 0u;
            const uint32_t vis = c.past_len + (causal ? M : 0u);
            uint64_t digs[kMaxDecodeM];
            for (uint32_t m = 0; m < M && m < kMaxDecodeM; ++m) {
                digs[m] = mix64(digest(slot, lay, causal ? c.past_len + m + 1u : vis, hot) ^ m);
            }
            write_out(c.payload_offset, M, digs);
            r.payload_bytes = static_cast<uint32_t>(decode_rsp_bytes(M));
            if ((c.flags & kPro7FlagStashTopk) != 0u) bump_stash(slot, lay, M, digs[0], r);
            return;
        }
        case Pro7Opcode::DsaDecodeRolmR2: {
            const uint32_t M = c.n_tokens;
            const bool lend = (c.flags & kPro7FlagLendDonor) != 0u;
            const uint32_t gen = sgen_[slot][lay], st_m = sm_[slot][lay];
            const bool gen_miss = (gen == 0u) || (!lend && c.aux != 0u && gen != c.aux);
            const bool m_miss = (st_m == 0u) || (!lend && M > st_m);
            if (gen_miss || m_miss) {
                r.status = static_cast<uint32_t>(Pro7Status::OverflowFallback);
                r.reserved = gen;
                return;
            }
            uint64_t digs[kMaxDecodeM];
            for (uint32_t m = 0; m < M; ++m) digs[m] = mix64(sdig_[slot][lay] ^ (lend ? c.aux : 0u) ^ m);
            write_out(c.payload_offset, M, digs);
            r.payload_bytes = static_cast<uint32_t>(decode_rsp_bytes(M));
            return;
        }
        case Pro7Opcode::DsaDecodeBatchSlots: {
            Pro7BatchSlotsHdr bh{};
            std::memcpy(&bh, qo_ + c.payload_offset, sizeof(bh));
            const uint32_t nq = c.n_tokens;
            uint64_t digs[kMaxPro7Slots];
            for (uint32_t i = 0; i < nq; ++i) {
                const auto& e = bh.entries[i];
                digs[i] = mix64(digest(e.slot_id, c.layer, e.past_len, e.hot_prefix_end) ^ 0xBA7Cu);
                if ((c.flags & kPro7FlagStashTopk) != 0u) { Pro7RspDesc tmp{}; bump_stash(e.slot_id, c.layer, 1u, digs[i], tmp); }
            }
            write_out(c.payload_offset, nq, digs);
            r.payload_bytes = static_cast<uint32_t>(batch_slots_rsp_bytes(nq));
            return;
        }
        default:
            r.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            return;
        }
    }

    void loop() {
        while (!stop_.load(std::memory_order_acquire)) {
            Pro7CmdDesc c{};
            if (!cmd_->try_pop(c)) { std::this_thread::yield(); continue; }
            Pro7RspDesc r{};
            r.seq = c.seq;
            r.payload_offset = c.payload_offset;
            r.layer = c.layer;
            handle(c, r);
            sign_rsp(r);
            while (!rsp_->try_push(r) && !stop_.load(std::memory_order_acquire)) std::this_thread::yield();
            if (static_cast<Pro7Opcode>(c.opcode) == Pro7Opcode::Shutdown) break;
        }
    }
};

// ---------------------------------------------------------------------------
// Engine-like twin driver: identical op script on E (eager) and L (lazy)
// ---------------------------------------------------------------------------
struct Rig {
    std::unique_ptr<MockSidecar> mock;
    ipc::Pro7IpcClient cli;
    uint32_t host_gen[kS][kL] = {};
};

uint64_t lse_digest(const float* lse) {
    uint64_t d = 0;
    for (uint32_t i = 0; i < kQHeads; ++i) d |= (static_cast<uint64_t>(lse[i]) & 0xFull) << (4u * i);
    return d;
}

class Twin {
public:
    Rig E, L;
    uint32_t n_slots = 1;
    uint32_t synced[kS][kL] = {};
    uint32_t pos[kS] = {};
    std::vector<uint32_t> ver[kS];
    uint32_t ver_ctr = 1;
    uint64_t ops = 0, mismatches = 0;
    bool use_lazy_api_on_L = true;   // false => naive negative control is not used here

    Twin(uint64_t max_ctx, uint32_t slots, bool lazy_on, const char* tag) {
        E.mock = std::make_unique<MockSidecar>(max_ctx, (std::string(tag) + "E").c_str());
        L.mock = std::make_unique<MockSidecar>(max_ctx, (std::string(tag) + "L").c_str());
        ok_ = E.mock->ok() && L.mock->ok() &&
              E.cli.connect(E.mock->path(), 2000u, 4000u) && L.cli.connect(L.mock->path(), 2000u, 4000u);
        if (ok_ && slots > 1u) ok_ = E.cli.configure_slots(slots) && L.cli.configure_slots(slots);
        n_slots = slots;
        L.cli.set_lazy_truncate(lazy_on);
        for (uint32_t s = 0; s < kS; ++s) ver[s].assign(max_ctx, 0u);
    }
    bool ok() const { return ok_; }
    uint64_t stride() { return E.mock->stride(); }

    void rows(uint32_t s, uint32_t l, uint32_t a, uint32_t n, std::vector<uint8_t>& kv, std::vector<uint8_t>& ix) {
        kv.assign(size_t(n) * kK4V2RowBytes, 0);
        ix.assign(size_t(n) * kIdxI4RowBytes, 0);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t t = a + i;
            uint64_t st = mix64((uint64_t{s} << 56) ^ (uint64_t{l} << 48) ^ (uint64_t{ver[s][t]} << 24) ^ t);
            for (uint32_t b = 0; b < kK4V2RowBytes; b += 8) { st = mix64(st); std::memcpy(&kv[size_t(i) * kK4V2RowBytes + b], &st, 8); }
            for (uint32_t b = 0; b < kIdxI4RowBytes; b += 8) { st = mix64(st); std::memcpy(&ix[size_t(i) * kIdxI4RowBytes + b], &st, 8); }
        }
    }
    void cmp(bool okE, bool okL, uint64_t dE, uint64_t dL, int line) {
        ++ops;
        if (okE != okL || (okE && dE != dL)) {
            ++mismatches;
            if (mismatches <= 8) std::fprintf(stderr, "  twin mismatch line %d okE=%d okL=%d dE=%llx dL=%llx\n",
                                              line, okE, okL, (unsigned long long)dE, (unsigned long long)dL);
        }
    }

    void prompt(uint32_t s, uint32_t n) {
        std::vector<uint8_t> kv, ix;
        for (uint32_t t = 0; t < n; ++t) ver[s][t] = ver_ctr;
        ++ver_ctr;
        for (uint32_t l = 0; l < kL; ++l) {
            rows(s, l, 0, n, kv, ix);
            const bool a = E.cli.append_kv_rows_slot(s, l, 0, n, kv.data(), ix.data());
            const bool b = L.cli.append_kv_rows_slot(s, l, 0, n, kv.data(), ix.data());
            cmp(a, b, 0, 0, __LINE__);
            synced[s][l] = n;
        }
        pos[s] = n;
    }

    void truncate_both(uint32_t s, uint32_t np) {
        bool a, b;
        if (n_slots == 1u) {
            a = E.cli.truncate_sequence(np);
            b = L.cli.truncate_sequence_lazy(np);
        } else {
            a = E.cli.truncate_slot(s, np);
            b = L.cli.truncate_slot_lazy(s, np);
        }
        cmp(a, b, 0, 0, __LINE__);
        for (uint32_t l = 0; l < kL; ++l) {
            synced[s][l] = std::min(synced[s][l], np);
            E.host_gen[s][l] = 0u;   // engine: pro7_slot_stash_gen_ zeroed on truncate
            L.host_gen[s][l] = 0u;
        }
        pos[s] = np;
    }

    // One MTP verify round of M rows at pos[s]; n_acc accepted drafts -> rewind to pos+n_acc+1.
    void round(uint32_t s, uint32_t M, uint32_t n_acc, bool stash, bool causal = true) {
        const uint32_t P = pos[s];
        for (uint32_t t = P; t < P + M; ++t) ver[s][t] = ver_ctr;
        ++ver_ctr;
        std::vector<float> q(size_t(M) * kQHeads * kHeadDim, 0.25f), w(size_t(M) * kIdxHeads, 1.0f);
        std::vector<float> oE(q.size()), oL(q.size()), lE(size_t(M) * kQHeads), lL(size_t(M) * kQHeads);
        std::vector<uint8_t> kv, ix;
        const uint32_t fl = kPro7FlagEden | kPro7FlagBox64 | (causal ? kPro7FlagCausal : 0u) |
                            (stash ? kPro7FlagStashTopk : 0u);
        for (uint32_t l = 0; l < kL; ++l) {
            const uint32_t a = synced[s][l];
            const uint32_t n = P + M - a;
            rows(s, l, a, n, kv, ix);
            uint32_t gE = 0, gL = 0;
            const bool okE = E.cli.append_and_attend_remote_dsa_slot(
                s, l, a, n, kv.data(), ix.data(), kK4V2RowBytes, M, q.data(), w.data(), P + M,
                oE.data(), lE.data(), nullptr, 64u, 0u, fl, -1, -1, &gE);
            const bool okL = L.cli.append_and_attend_remote_dsa_slot(
                s, l, a, n, kv.data(), ix.data(), kK4V2RowBytes, M, q.data(), w.data(), P + M,
                oL.data(), lL.data(), nullptr, 64u, 0u, fl, -1, -1, &gL);
            uint64_t dE = 0, dL = 0;
            for (uint32_t m = 0; m < M; ++m) { dE = mix64(dE ^ lse_digest(&lE[m * kQHeads])); dL = mix64(dL ^ lse_digest(&lL[m * kQHeads])); }
            cmp(okE, okL, dE, dL, __LINE__);
            cmp(gE != 0u, gL != 0u, 0, 0, __LINE__);
            E.host_gen[s][l] = gE;
            L.host_gen[s][l] = gL;
            synced[s][l] = P + M;
        }
        pos[s] = P + M;
        const uint32_t np = P + n_acc + 1u;
        if (np < P + M) truncate_both(s, np);
    }

    void attend(uint32_t s, uint32_t l, bool stash = false) {
        const uint32_t vis = synced[s][l];
        if (vis == 0u) return;
        std::vector<float> q(size_t(kQHeads) * kHeadDim, 0.5f), w(kIdxHeads, 1.0f), oE(q.size()), oL(q.size()), lE(kQHeads), lL(kQHeads);
        uint32_t gE = 0, gL = 0;
        const uint32_t fl = kPro7FlagEden | kPro7FlagBox64 | (stash ? kPro7FlagStashTopk : 0u);
        const bool a = E.cli.attend_remote_dsa_slot(s, l, 1u, q.data(), w.data(), vis, oE.data(), lE.data(), nullptr, 64u, 0u, fl, -1, -1, &gE);
        const bool b = L.cli.attend_remote_dsa_slot(s, l, 1u, q.data(), w.data(), vis, oL.data(), lL.data(), nullptr, 64u, 0u, fl, -1, -1, &gL);
        cmp(a, b, lse_digest(lE.data()), lse_digest(lL.data()), __LINE__);
        if (stash) { cmp(gE != 0u, gL != 0u, 0, 0, __LINE__); E.host_gen[s][l] = gE; L.host_gen[s][l] = gL; }
    }

    void prefill(uint32_t s, uint32_t l, uint32_t M) {
        if (synced[s][l] < M) return;
        const uint32_t past = synced[s][l] - M;
        std::vector<float> q(size_t(M) * kQHeads * kHeadDim, 0.125f), qi(size_t(M) * kIdxHeads * kIdxDim, 0.1f),
            w(size_t(M) * kIdxHeads, 1.0f), oE(q.size()), oL(q.size()), lE(size_t(M) * kQHeads), lL(size_t(M) * kQHeads);
        const bool a = E.cli.attend_remote_prefill_chunk(s, l, M, past, q.data(), qi.data(), w.data(), oE.data(), lE.data());
        const bool b = L.cli.attend_remote_prefill_chunk(s, l, M, past, q.data(), qi.data(), w.data(), oL.data(), lL.data());
        uint64_t dE = 0, dL = 0;
        for (uint32_t m = 0; m < M; ++m) { dE = mix64(dE ^ lse_digest(&lE[m * kQHeads])); dL = mix64(dL ^ lse_digest(&lL[m * kQHeads])); }
        cmp(a, b, dE, dL, __LINE__);
    }

    // mode 0: ROLM with host gen (engine-gated: skip if 0); 1: ROLM aux=0 (no gen check); 2: LEND
    void rolm(uint32_t s, uint32_t l, int mode) {
        if (mode == 0 && (E.host_gen[s][l] == 0u || L.host_gen[s][l] == 0u)) {
            cmp(E.host_gen[s][l] != 0u, L.host_gen[s][l] != 0u, 0, 0, __LINE__);
            return;
        }
        std::vector<float> q(size_t(kQHeads) * kHeadDim, 0.5f), oE(q.size()), oL(q.size()), lE(kQHeads), lL(kQHeads);
        bool a, b;
        if (mode == 2) {
            a = E.cli.attend_remote_lend_donor_far(s, l, 1u, q.data(), synced[s][l], oE.data(), lE.data());
            b = L.cli.attend_remote_lend_donor_far(s, l, 1u, q.data(), synced[s][l], oL.data(), lL.data());
        } else {
            a = E.cli.attend_remote_dsa_rolm_r2(s, l, 1u, q.data(), oE.data(), lE.data(), mode == 0 ? E.host_gen[s][l] : 0u);
            b = L.cli.attend_remote_dsa_rolm_r2(s, l, 1u, q.data(), oL.data(), lL.data(), mode == 0 ? L.host_gen[s][l] : 0u);
        }
        cmp(a, b, lse_digest(lE.data()), lse_digest(lL.data()), __LINE__);
    }

    void batch(uint32_t l) {
        if (n_slots < 2u) return;
        std::vector<float> q(size_t(kS) * kQHeads * kHeadDim, 0.5f), w(size_t(kS) * kIdxHeads, 1.0f);
        std::vector<float> oE(q.size()), oL(q.size()), lE(size_t(kS) * kQHeads), lL(size_t(kS) * kQHeads);
        ipc::BatchSlotQuery qE[kS], qL[kS];
        uint32_t nq = 0;
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (synced[s][l] == 0u) continue;
            for (auto* qq : {&qE[nq], &qL[nq]}) {
                qq->slot_id = s; qq->max_pos = synced[s][l]; qq->hot_prefix_end = 0u; qq->topk = 64u;
                qq->query_f32 = q.data() + size_t(nq) * kQHeads * kHeadDim; qq->weights_f32 = w.data() + size_t(nq) * kIdxHeads;
            }
            qE[nq].out_o_f32 = oE.data() + size_t(nq) * kQHeads * kHeadDim; qE[nq].out_lse_f32 = lE.data() + size_t(nq) * kQHeads;
            qL[nq].out_o_f32 = oL.data() + size_t(nq) * kQHeads * kHeadDim; qL[nq].out_lse_f32 = lL.data() + size_t(nq) * kQHeads;
            ++nq;
        }
        if (nq == 0u) return;
        const bool a = E.cli.attend_remote_dsa_batch_slots(l, qE, nq);
        const bool b = L.cli.attend_remote_dsa_batch_slots(l, qL, nq);
        uint64_t dE = 0, dL = 0;
        for (uint32_t i = 0; i < nq; ++i) { dE = mix64(dE ^ lse_digest(&lE[i * kQHeads])); dL = mix64(dL ^ lse_digest(&lL[i * kQHeads])); }
        cmp(a, b, dE, dL, __LINE__);
    }

    // Pair RPC that rewrites [a, a+n) strictly inside the valid prefix (end < frontier) + read.
    void pair_rewrite(uint32_t s, uint32_t l, uint32_t a, uint32_t n, uint32_t max_pos) {
        std::vector<float> q(size_t(kQHeads) * kHeadDim, 0.25f), w(kIdxHeads, 1.0f), oE(q.size()), oL(q.size()), lE(kQHeads), lL(kQHeads);
        std::vector<uint8_t> kv, ix;
        rows(s, l, a, n, kv, ix);
        const bool okE = E.cli.append_and_attend_remote_dsa_slot(s, l, a, n, kv.data(), ix.data(), kK4V2RowBytes, 1u,
                                                                 q.data(), w.data(), max_pos, oE.data(), lE.data());
        const bool okL = L.cli.append_and_attend_remote_dsa_slot(s, l, a, n, kv.data(), ix.data(), kK4V2RowBytes, 1u,
                                                                 q.data(), w.data(), max_pos, oL.data(), lL.data());
        cmp(okE, okL, lse_digest(lE.data()), lse_digest(lL.data()), __LINE__);
    }

    // Catch-up sync without read (pro7_sync_append_layer_rows) of [synced, pos).
    void catch_up(uint32_t s, uint32_t l) {
        const uint32_t a = synced[s][l];
        if (a >= pos[s]) return;
        std::vector<uint8_t> kv, ix;
        rows(s, l, a, pos[s] - a, kv, ix);
        const bool x = E.cli.append_kv_rows_slot(s, l, a, pos[s] - a, kv.data(), ix.data());
        const bool y = L.cli.append_kv_rows_slot(s, l, a, pos[s] - a, kv.data(), ix.data());
        cmp(x, y, 0, 0, __LINE__);
        synced[s][l] = pos[s];
    }

    void eager_reset_all() {
        const bool a = E.cli.reset_sequence();
        const bool b = L.cli.reset_sequence();
        cmp(a, b, 0, 0, __LINE__);
        for (uint32_t s = 0; s < kS; ++s) {
            pos[s] = 0;
            for (uint32_t l = 0; l < kL; ++l) { synced[s][l] = 0; E.host_gen[s][l] = L.host_gen[s][l] = 0; }
        }
    }

    // Readable-state parity (pre-flush) + full parity after flush. Returns #violations.
    uint64_t final_state_check(bool do_flush) {
        uint64_t bad = 0;
        const uint64_t st = stride();
        uint8_t pre_bits[kS][kL] = {};
        for (uint32_t s = 0; s < n_slots; ++s) {
            const uint64_t tb = uint64_t{s} * st;
            for (uint32_t l = 0; l < kL; ++l) {
                const uint32_t F = synced[s][l];
                for (uint64_t t = 0; t < F; ++t) bad += (E.mock->row(l, tb + t) != L.mock->row(l, tb + t));
                pre_bits[s][l] = L.cli.lazy_state_bits(s, l);
                // Readable blocks: a pending (unfolded) layer is flushed before any read, so only
                // its full blocks below the frontier are readable as-is.
                const uint64_t b_end = (pre_bits[s][l] & 1u) ? (tb + F) / 64u : (tb + F + 63u) / 64u;
                for (uint64_t b = tb / 64u; b < b_end; ++b) bad += (E.mock->blk_proj(l, b) != L.mock->blk_proj(l, b));
                if ((pre_bits[s][l] & 2u) == 0u) {
                    const uint32_t ge = E.mock->stash_gen(s, l), gl = L.mock->stash_gen(s, l);
                    bad += ((ge != 0u) != (gl != 0u));
                    if (ge && gl) bad += (E.mock->stash_m(s, l) != L.mock->stash_m(s, l)) + (E.mock->stash_dig(s, l) != L.mock->stash_dig(s, l));
                } else {
                    bad += (E.mock->stash_gen(s, l) != 0u);  // eager stash was invalidated and never refreshed
                }
            }
        }
        if (!do_flush) return bad;
        bad += !L.cli.flush_lazy_truncates();
        bad += (L.cli.lazy_dirty_layers() != 0u);
        for (uint32_t s = 0; s < n_slots; ++s) {
            const uint64_t tb = uint64_t{s} * st;
            const uint64_t tend = (n_slots == 1u) ? st : tb + st;
            for (uint32_t l = 0; l < kL; ++l) {
                for (uint64_t b = tb / 64u; b < (tend + 63u) / 64u; ++b) bad += (E.mock->blk_proj(l, b) != L.mock->blk_proj(l, b));
                if (pre_bits[s][l] == 4u) continue;  // tail-only flush after a fresh re-stash (documented caveat)
                const uint32_t ge = E.mock->stash_gen(s, l), gl = L.mock->stash_gen(s, l);
                bad += ((ge != 0u) != (gl != 0u));
            }
        }
        const auto sE = E.cli.stats(true), sL = L.cli.stats(true);
        bad += (sE.remote_tokens != sL.remote_tokens);
        return bad;
    }

private:
    bool ok_ = false;
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_default_off_wire_invariance() {
    // Same script; rig A uses eager API, rig B uses *_lazy API with lazy OFF => identical descriptors.
    MockSidecar ma(8192, "offA"), mb(8192, "offB");
    ipc::Pro7IpcClient a, b;
    CHECK(ma.ok() && mb.ok());
    CHECK(a.connect(ma.path(), 2000u, 4000u) && b.connect(mb.path(), 2000u, 4000u));
    CHECK(!b.lazy_truncate_enabled());
    std::vector<uint8_t> kv(300 * kK4V2RowBytes, 7), ix(300 * kIdxI4RowBytes, 9);
    std::vector<float> q(4 * kQHeads * kHeadDim, 0.25f), w(4 * kIdxHeads, 1.0f), o(q.size()), lse(4 * kQHeads);
    for (auto* c : {&a, &b}) {
        for (uint32_t l = 0; l < kL; ++l) CHECK(c->append_kv_rows(l, 0, 200, kv.data(), ix.data()));
    }
    for (int r = 0; r < 20; ++r) {
        const uint32_t P = 200 + 2 * r;
        for (auto* c : {&a, &b}) {
            for (uint32_t l = 0; l < kL; ++l) {
                CHECK(c->append_and_attend_remote_dsa(l, P, 4, kv.data(), ix.data(), kK4V2RowBytes, 4, q.data(), w.data(),
                                                      P + 4, o.data(), lse.data(), nullptr, 64u, 0u,
                                                      kPro7FlagEden | kPro7FlagBox64 | kPro7FlagCausal));
            }
        }
        CHECK(a.truncate_sequence(P + 2));
        CHECK(b.truncate_sequence_lazy(P + 2));
    }
    CHECK(a.reset_sequence() && b.reset_sequence());
    const auto la = ma.log(), lb = mb.log();
    CHECK(la.size() == lb.size());
    bool same = la.size() == lb.size();
    for (size_t i = 0; same && i < la.size(); ++i) same = (la[i] == lb[i]);
    CHECK(same);
    CHECK(ma.reset_rpcs() == 21u && mb.reset_rpcs() == 21u);
    const auto st = b.stats(true);
    CHECK(!st.lazy_truncate_enabled && st.lazy_truncates_deferred == 0u && st.lazy_truncates_folded == 0u &&
          st.lazy_truncates_flushed == 0u);
    CHECK(b.lazy_dirty_layers() == 0u);
    a.disconnect(false);
    b.disconnect(false);
}

void test_single_double_triple_reject() {
    for (int depth = 1; depth <= 3; ++depth) {
        Twin tw(8192, 1, true, ("rej" + std::to_string(depth)).c_str());
        CHECK(tw.ok());
        tw.prompt(0, 133);   // unaligned prompt: partial Box64 blocks everywhere
        for (int r = 0; r < 40; ++r) {
            // depth consecutive rejected rounds, then one fully accepted round
            for (int k = 0; k < depth; ++k) tw.round(0, 4, static_cast<uint32_t>((r + k) % 3), (r & 1) != 0);
            tw.round(0, 4, 3, true);
            if (r % 5 == 0) tw.attend(0, static_cast<uint32_t>(r % kL));
        }
        // back-to-back truncates with no append in between (double / triple rewind)
        for (int k = 0; k < depth; ++k) tw.truncate_both(0, tw.pos[0] - 1u);
        for (uint32_t l = 0; l < kL; ++l) tw.attend(0, l);
        tw.round(0, 4, 1, true);
        CHECK(tw.mismatches == 0u);
        CHECK(tw.final_state_check(true) == 0u);
        const auto sL = tw.L.cli.stats(true);
        CHECK(sL.lazy_truncate_enabled);
        CHECK(sL.lazy_truncates_deferred > 0u);
        CHECK(sL.lazy_truncates_folded > 0u);
        CHECK(tw.L.mock->reset_rpcs() < tw.E.mock->reset_rpcs());
        if (depth == 1) {
            std::printf("  reject depth=1: E ResetSeq=%llu L ResetSeq=%llu deferred=%llu folded=%llu flushed=%llu\n",
                        (unsigned long long)tw.E.mock->reset_rpcs(), (unsigned long long)tw.L.mock->reset_rpcs(),
                        (unsigned long long)sL.lazy_truncates_deferred, (unsigned long long)sL.lazy_truncates_folded,
                        (unsigned long long)sL.lazy_truncates_flushed);
        }
    }
}

void test_pair_path_zero_rpc() {
    // 432K-style decode: every rejected round is folded by the next pair RPC -> 0 ResetSeq.
    Twin tw(8192, 1, true, "zero");
    CHECK(tw.ok());
    tw.prompt(0, 200);
    const uint64_t e0 = tw.E.mock->reset_rpcs(), l0 = tw.L.mock->reset_rpcs();
    const uint64_t lt0 = tw.L.mock->total_rpcs();
    const uint64_t et0 = tw.E.mock->total_rpcs();
    for (int r = 0; r < 100; ++r) tw.round(0, 4, static_cast<uint32_t>(r % 3), false);  // all rejected
    CHECK(tw.mismatches == 0u);
    CHECK(tw.E.mock->reset_rpcs() - e0 == 100u);
    CHECK(tw.L.mock->reset_rpcs() - l0 == 0u);
    CHECK((tw.E.mock->total_rpcs() - et0) - (tw.L.mock->total_rpcs() - lt0) == 100u);
    const auto sL = tw.L.cli.stats(true);
    CHECK(sL.lazy_truncates_deferred == 100u);
    CHECK(sL.lazy_truncates_folded == 99u * kL);  // the 100th rewind is still pending
    CHECK(sL.lazy_truncates_flushed == 0u);
    CHECK(tw.final_state_check(true) == 0u);
    std::printf("  pair path: 100 rejected rounds -> eager ResetSeq=100, lazy ResetSeq=0 (folded=%llu)\n",
                (unsigned long long)sL.lazy_truncates_folded);
}

void test_b4_multislot_isolation() {
    Twin tw(16384, 4, true, "b4");
    CHECK(tw.ok());
    CHECK(tw.stride() >= 2048u);
    for (uint32_t s = 0; s < 4; ++s) tw.prompt(s, 97 + 31 * s);
    tw.round(1, 4, 0, true);                 // reject on slot 1 only
    for (uint32_t s : {0u, 2u, 3u}) for (uint32_t l = 0; l < kL; ++l) CHECK(tw.L.cli.lazy_state_bits(s, l) == 0u);
    for (uint32_t l = 0; l < kL; ++l) CHECK(tw.L.cli.lazy_state_bits(1, l) == 7u);
    const uint64_t f0 = tw.L.cli.stats(true).lazy_truncates_flushed;
    for (uint32_t s : {0u, 2u, 3u}) for (uint32_t l = 0; l < kL; ++l) tw.attend(s, l);  // other slots: no flush
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f0);
    tw.batch(3);                             // batch read touching pending slot 1 -> ONE coalesced slot-1 flush
    for (uint32_t l = 0; l < kL; ++l) CHECK(tw.L.cli.lazy_state_bits(1, l) == 0u);
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f0 + 1u);
    CHECK(tw.mismatches == 0u);
    for (int r = 0; r < 30; ++r) {
        for (uint32_t s = 0; s < 4; ++s) tw.round(s, 4, static_cast<uint32_t>((r + s) % 4), ((r + s) & 1) != 0);
        if (r % 4 == 0) tw.batch(static_cast<uint32_t>(r % kL));
        if (r % 7 == 0) tw.rolm(static_cast<uint32_t>(r % 4), static_cast<uint32_t>(r % kL), 0);
    }
    CHECK(tw.mismatches == 0u);
    CHECK(tw.final_state_check(true) == 0u);
    CHECK(tw.L.mock->reset_rpcs() < tw.E.mock->reset_rpcs());
}

void test_b4_truncate_sequence_all_slots() {
    // truncate_sequence with num_slots=4 is a kSlotAll reset on the sidecar.
    Twin tw(16384, 4, true, "b4all");
    CHECK(tw.ok());
    for (uint32_t s = 0; s < 4; ++s) tw.prompt(s, 150);
    std::vector<uint8_t> kv, ix;
    for (uint32_t s = 0; s < 4; ++s) tw.round(s, 4, 3, false);  // all at 154
    CHECK(tw.E.cli.truncate_sequence(152) && tw.L.cli.truncate_sequence_lazy(152));
    for (uint32_t s = 0; s < 4; ++s) { tw.pos[s] = 152; for (uint32_t l = 0; l < kL; ++l) tw.synced[s][l] = 152; }
    for (uint32_t s = 0; s < 4; ++s) for (uint32_t l = 0; l < kL; ++l) CHECK(tw.L.cli.lazy_state_bits(s, l) == 7u);
    for (uint32_t l = 0; l < kL; ++l) tw.batch(l);
    for (uint32_t s = 0; s < 4; ++s) tw.round(s, 4, 2, true);
    CHECK(tw.mismatches == 0u);
    CHECK(tw.final_state_check(true) == 0u);
}

void test_rolm_lend_flush() {
    Twin tw(8192, 1, true, "rolm");
    CHECK(tw.ok());
    tw.prompt(0, 190);
    tw.round(0, 4, 3, true);                 // fresh stash on all layers
    for (uint32_t l = 0; l < kL; ++l) tw.rolm(0, l, 0);   // both succeed
    tw.round(0, 4, 0, true);                 // stash + reject -> lazy pending
    const uint64_t f0 = tw.L.cli.stats(true).lazy_truncates_flushed;
    tw.rolm(0, 2, 1);                        // ROLM aux=0 (no gen check): eager OverflowFallback, lazy must flush
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f0 + 1u);  // coalesced kLayerAll flush
    for (uint32_t l = 0; l < kL; ++l) CHECK(tw.L.cli.lazy_state_bits(0, l) == 0u);
    tw.rolm(0, 5, 2);                        // LEND: stash already invalidated -> both OverflowFallback
    tw.round(0, 4, 0, true);                 // new pending
    tw.round(0, 4, 3, false);                // fold all layers (no re-stash): only STASH stays set, tail healed
    for (uint32_t l = 0; l < kL; ++l) CHECK(tw.L.cli.lazy_state_bits(0, l) == 2u);
    const uint64_t f2 = tw.L.cli.stats(true).lazy_truncates_flushed;
    tw.attend(0, 1);                         // plain decode read: stash irrelevant -> no flush
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f2);
    tw.attend(0, 3, true);                   // re-stash of (0,3) clears its STASH bit without any RPC
    CHECK(tw.L.cli.lazy_state_bits(0, 3) == 0u);
    tw.rolm(0, 5, 2);                        // LEND with stale stash -> flush (0,5) (per-layer: (0,3) is clean)
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f2 + 1u);
    CHECK(tw.L.cli.lazy_state_bits(0, 5) == 0u && tw.L.cli.lazy_state_bits(0, 4) == 2u);
    tw.rolm(0, 3, 0);                        // fresh re-stash on (0,3): both succeed, no flush
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f2 + 1u);
    tw.round(0, 4, 3, true);                 // fold remaining layers + re-stash
    for (uint32_t l = 0; l < kL; ++l) { tw.rolm(0, l, 0); tw.rolm(0, l, 1); tw.rolm(0, l, 2); }
    // Pending with re-stash in the same pair RPC: stash bit clears, no flush needed for ROLM.
    tw.round(0, 4, 1, true);
    tw.round(0, 4, 3, true);
    const uint64_t f1 = tw.L.cli.stats(true).lazy_truncates_flushed;
    for (uint32_t l = 0; l < kL; ++l) tw.rolm(0, l, 0);
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f1);
    CHECK(tw.mismatches == 0u);
    CHECK(tw.final_state_check(true) == 0u);
}

void test_standalone_read_and_negative_control() {
    // P=60, M=8 completes Box64 block 0 with rows 60..63; reject to 62 leaves block 0 stale-Built
    // on the sidecar unless the truncate is applied. A read at vis=62 must see block 0 INVALID.
    Twin tw(8192, 1, true, "neg");
    CHECK(tw.ok());
    tw.prompt(0, 60);
    tw.round(0, 8, 1, false);                // rows 60..67, accept 2 -> rewind to 62
    CHECK(tw.pos[0] == 62u);
    const uint64_t f0 = tw.L.cli.stats(true).lazy_truncates_flushed;
    tw.attend(0, 0);                         // standalone read: lazy must flush (pending partial block)
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f0 + 1u);
    CHECK(tw.mismatches == 0u);
    CHECK(tw.E.mock->blk_proj(0, 0) == kInvalidBlk && tw.L.mock->blk_proj(0, 0) == kInvalidBlk);

    // Negative control: a naive client that simply skips the truncate RPC diverges.
    MockSidecar mn(8192, "naive");
    ipc::Pro7IpcClient naive;
    CHECK(mn.ok() && naive.connect(mn.path(), 2000u, 4000u));
    std::vector<uint8_t> kv, ix;
    tw.rows(0, 1, 0, 68, kv, ix);            // same bytes as the twin for layer 1 rows [0, 68) pre-rewind
    // (ver[] of rows 62..67 now differs from the rejected round only for rows re-appended later;
    //  rows 62..67 here are the rejected ones, exactly what a naive sidecar would keep.)
    CHECK(naive.append_kv_rows(1, 0, 68, kv.data(), ix.data()));
    std::vector<float> q(size_t(kQHeads) * kHeadDim, 0.5f), w(kIdxHeads, 1.0f), o(q.size()), lN(kQHeads), lE(kQHeads);
    CHECK(naive.attend_remote_dsa(1, 1u, q.data(), w.data(), 62, o.data(), lN.data()));
    CHECK(tw.E.cli.attend_remote_dsa(1, 1u, q.data(), w.data(), 62, o.data(), lE.data()));
    CHECK(lse_digest(lN.data()) != lse_digest(lE.data()));  // digest detects stale Box64 block 0
    CHECK(mn.blk_proj(1, 0) != kInvalidBlk);
    naive.disconnect(false);
}

void test_eager_interplay_gap_and_config() {
    Twin tw(8192, 1, true, "mix");
    CHECK(tw.ok());
    tw.prompt(0, 250);
    tw.round(0, 4, 0, true);                 // pending at 251
    // Eager truncate at/below frontier subsumes the pending without a flush.
    const uint64_t f0 = tw.L.cli.stats(true).lazy_truncates_flushed;
    CHECK(tw.E.cli.truncate_sequence(249) && tw.L.cli.truncate_sequence(249));
    for (uint32_t l = 0; l < kL; ++l) tw.synced[0][l] = 249;
    tw.pos[0] = 249;
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f0);
    CHECK(tw.L.cli.lazy_dirty_layers() == 0u);
    // Eager truncate ABOVE the frontier while pending -> exact eager ordering (flush first).
    tw.round(0, 4, 1, false);                // pending at 251, frontier 251
    CHECK(tw.E.cli.truncate_sequence(300) && tw.L.cli.truncate_sequence(300));
    CHECK(tw.L.cli.lazy_dirty_layers() == 0u);
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed > f0);
    // Gap (non-contiguous) append while pending -> flush first, then identical.
    tw.round(0, 4, 0, false);                // pending at 252
    {
        std::vector<uint8_t> kv, ix;
        for (uint32_t t = 260; t < 270; ++t) tw.ver[0][t] = 777u;
        tw.rows(0, 6, 260, 10, kv, ix);
        CHECK(tw.E.cli.append_kv_rows(6, 260, 10, kv.data(), ix.data()) == tw.L.cli.append_kv_rows(6, 260, 10, kv.data(), ix.data()));
        CHECK(tw.L.cli.lazy_state_bits(0, 6) == 0u);
    }
    for (uint32_t l = 0; l < kL; ++l) if (l != 6) tw.attend(0, l);
    CHECK(tw.mismatches == 0u);
    CHECK(tw.final_state_check(false) == 0u);
    // Pair RPC whose append ends BELOW the pending frontier: cannot fold -> must flush before read.
    {
        Twin t3(8192, 1, true, "sub");
        CHECK(t3.ok());
        t3.prompt(0, 60);
        t3.round(0, 8, 1, false);            // rows 60..67 complete block 0; rewind to 62 (pending)
        const uint64_t f3 = t3.L.cli.stats(true).lazy_truncates_flushed;
        t3.pair_rewrite(0, 2, 50, 5, 62);    // append [50,55) < 62, read vis=62 -> flush required
        CHECK(t3.L.cli.stats(true).lazy_truncates_flushed == f3 + 1u);
        CHECK(t3.mismatches == 0u);
        CHECK(t3.final_state_check(true) == 0u);
    }
    // ConfigureSlots is a full reset: clears lazy state.
    tw.round(0, 4, 0, false);
    CHECK(tw.L.cli.lazy_dirty_layers() > 0u);
    CHECK(tw.L.cli.configure_slots(2) && tw.E.cli.configure_slots(2));
    CHECK(tw.L.cli.lazy_dirty_layers() == 0u);
    // Disabling lazy flushes everything.
    Twin t2(8192, 1, true, "dis");
    CHECK(t2.ok());
    t2.prompt(0, 100);
    t2.round(0, 4, 0, false);
    CHECK(t2.L.cli.lazy_dirty_layers() == kL);
    t2.L.cli.set_lazy_truncate(false);
    CHECK(t2.L.cli.lazy_dirty_layers() == 0u);
    CHECK(t2.L.cli.stats(true).lazy_truncates_flushed == 1u);  // coalesced kLayerAll flush
    for (uint32_t l = 0; l < kL; ++l) t2.attend(0, l);
    t2.round(0, 4, 0, false);                 // now eager on both
    CHECK(t2.L.mock->reset_rpcs() == t2.E.mock->reset_rpcs());
    CHECK(t2.mismatches == 0u);
    CHECK(t2.final_state_check(true) == 0u);
}

void test_tail_gap_after_fold() {
    // Block 3 (rows 192..255) is Built before a deep lazy rewind to 130 (hi = 300). A fold at
    // [130,132) clears PEND but the stale tail [132, 300) remains. A later gap append at 260
    // leaves block 3 untouched and makes it readable -> must flush (TAIL) before the gap append.
    Twin tw(8192, 1, true, "tail");
    CHECK(tw.ok());
    tw.prompt(0, 300);
    tw.truncate_both(0, 130);
    tw.pair_rewrite(0, 4, 130, 2, 132);
    tw.synced[0][4] = 132;
    CHECK((tw.L.cli.lazy_state_bits(0, 4) & 1u) == 0u);   // folded
    CHECK((tw.L.cli.lazy_state_bits(0, 4) & 4u) != 0u);   // stale tail still tracked
    std::vector<uint8_t> kv, ix;
    for (uint32_t t = 260; t < 270; ++t) tw.ver[0][t] = 4242u;
    tw.rows(0, 4, 260, 10, kv, ix);
    const uint64_t f0 = tw.L.cli.stats(true).lazy_truncates_flushed;
    CHECK(tw.E.cli.append_kv_rows(4, 260, 10, kv.data(), ix.data()));
    CHECK(tw.L.cli.append_kv_rows(4, 260, 10, kv.data(), ix.data()));
    CHECK(tw.L.cli.stats(true).lazy_truncates_flushed == f0 + 1u);
    tw.synced[0][4] = 270;
    tw.attend(0, 4);                          // reads across block 3
    CHECK(tw.E.mock->blk_proj(4, 3) == tw.L.mock->blk_proj(4, 3));
    CHECK(tw.mismatches == 0u);
}

void test_reset_zero_is_eager() {
    Twin tw(8192, 1, true, "rz");
    CHECK(tw.ok());
    tw.prompt(0, 64);
    tw.round(0, 4, 0, false);
    const uint64_t r0 = tw.L.mock->reset_rpcs();
    CHECK(tw.L.cli.truncate_sequence_lazy(0));   // pos 0 => always eager full reset
    CHECK(tw.L.mock->reset_rpcs() == r0 + 1u);
    CHECK(tw.L.cli.lazy_dirty_layers() == 0u);
}

void fuzz(uint32_t seed, uint32_t slots, int steps) {
    Twin tw(slots == 1u ? 8192 : 16384, slots, true, ("fz" + std::to_string(seed) + "_" + std::to_string(slots)).c_str());
    CHECK(tw.ok());
    std::mt19937 rng(seed);
    auto U = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
    for (uint32_t s = 0; s < slots; ++s) tw.prompt(s, 64 + U(200));
    const uint32_t cap = static_cast<uint32_t>(tw.stride()) - 64u;
    for (int i = 0; i < steps; ++i) {
        const uint32_t s = U(slots);
        const uint32_t l = U(kL);
        const uint32_t k = U(100);
        if (tw.pos[s] + 16u >= cap) { tw.truncate_both(s, 64u + U(100)); continue; }
        if (k < 55) {
            const uint32_t M = 1u + U(4);
            tw.round(s, M, U(M), U(2) != 0, U(8) != 0);
        } else if (k < 63) {
            tw.attend(s, l, U(2) != 0);
        } else if (k < 71) {
            tw.rolm(s, l, static_cast<int>(U(3)));
        } else if (k < 76) {
            tw.prefill(s, l, 1u + U(8));
        } else if (k < 82) {
            tw.batch(l);
        } else if (k < 88) {
            tw.catch_up(s, l);
        } else if (k < 92 && tw.pos[s] > 8u) {
            tw.truncate_both(s, tw.pos[s] - 1u - U(std::min<uint32_t>(tw.pos[s] - 2u, 6u)));  // back-to-back rewind
        } else if (k < 94) {
            // eager (non-lazy) engine-style truncate at/below frontier on both rigs (e.g. heal path)
            const uint32_t np = tw.pos[s] > 2u ? tw.pos[s] - 1u : tw.pos[s];
            const bool a = (slots == 1u) ? tw.E.cli.truncate_sequence(np) : tw.E.cli.truncate_slot(s, np);
            const bool b = (slots == 1u) ? tw.L.cli.truncate_sequence(np) : tw.L.cli.truncate_slot(s, np);
            tw.cmp(a, b, 0, 0, __LINE__);
            for (uint32_t ll = 0; ll < kL; ++ll) { tw.synced[s][ll] = std::min(tw.synced[s][ll], np); tw.E.host_gen[s][ll] = tw.L.host_gen[s][ll] = 0; }
            tw.pos[s] = np;
        } else if (k < 95 && slots == 1u) {
            tw.eager_reset_all();
            tw.prompt(0, 64 + U(200));
        } else {
            tw.round(s, 4, 3, true);
        }
    }
    CHECK(tw.mismatches == 0u);
    CHECK(tw.final_state_check(false) == 0u);
    CHECK(tw.final_state_check(true) == 0u);
    CHECK(tw.L.mock->reset_rpcs() <= tw.E.mock->reset_rpcs());
    static uint64_t tot_ops = 0, tot_e = 0, tot_l = 0;
    tot_ops += tw.ops; tot_e += tw.E.mock->reset_rpcs(); tot_l += tw.L.mock->reset_rpcs();
    if (seed == 17u + 15u && slots == 4u) {
        std::printf("  fuzz: %llu compared ops, ResetSeq eager=%llu lazy=%llu (-%.1f%%)\n",
                    (unsigned long long)tot_ops, (unsigned long long)tot_e, (unsigned long long)tot_l,
                    tot_e ? 100.0 * double(tot_e - tot_l) / double(tot_e) : 0.0);
    }
}

}  // namespace

int main() {
    test_default_off_wire_invariance();
    test_single_double_triple_reject();
    test_pair_path_zero_rpc();
    test_b4_multislot_isolation();
    test_b4_truncate_sequence_all_slots();
    test_rolm_lend_flush();
    test_standalone_read_and_negative_control();
    test_eager_interplay_gap_and_config();
    test_reset_zero_is_eager();
    test_tail_gap_after_fold();
    for (uint32_t seed = 17; seed < 33; ++seed) {
        fuzz(seed, 1u, 400);
        fuzz(seed, 4u, 400);
    }
    std::printf("test_w118_a_pro7_lazy_truncate_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
