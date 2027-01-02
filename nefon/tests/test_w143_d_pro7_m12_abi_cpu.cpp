// Wave-143-D (INV-24A Part 1): CPU-only verification of kMaxDecodeM = 8 -> 12
// zero-tiling unlock and kShmAbiVer = 1 -> 2 fail-closed ABI guard. 0% GPU.

#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_w143_d_pro7_m12_abi.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace ps = hf::pro7_sidecar;
namespace w = hf::nemochonk::w143d;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

static void test_constants_and_slot_budget() {
    CHECK(ps::kMaxDecodeM == 12u);
    CHECK(ps::kShmAbiVer == 2u);
    CHECK(ps::kShadowHeadMaxRows == 12u);
    CHECK(ps::Pro7ShmLayout::kQoSlotCount == 64ull);
    CHECK(ps::Pro7ShmLayout::kQoSlotBytes == 143360ull);
    CHECK(ps::Pro7ShmLayout::kAppendSlabOffset == 0x008C5000ull);
    CHECK(ps::decode_req_bytes(12u) == 110784ull);
    CHECK(ps::decode_rsp_bytes(12u) == 99072ull);
    CHECK(ps::Pro7ShmLayout::kQoSlotBytes - ps::decode_req_bytes(12u) == 32576ull);
    CHECK(ps::Pro7ShmLayout::kQoSlotBytes - ps::decode_rsp_bytes(12u) == 44288ull);
    CHECK(ps::wire_bytes_per_step(12u) == 1678848ull); // 1.601 MiB across 8 layers

    for (uint32_t m = 1u; m <= 12u; ++m) {
        CHECK(w::decode_fits_separate_qo_slot(m));
        CHECK(w::decode_rpc_iters(m) == 1u);
        CHECK(w::mqa_splits_per_row(60u, m) >= 5u);
        CHECK(w::mqa_active_ctas(60u, m) <= 60u);
        CHECK(4u * m <= 60u);
    }
    CHECK(!w::decode_fits_separate_qo_slot(0u));
    CHECK(!w::decode_fits_separate_qo_slot(13u));
    CHECK(w::decode_rpc_iters(13u) == 2u);
    CHECK(w::mqa_splits_per_row(60u, 12u) == 5u);
    CHECK(w::mqa_active_ctas(60u, 12u) == 60u);

    // Default 512 MiB workspace fits d_scores + d_topk_stash for 6.201M tokens @ M=12.
    CHECK(w::workspace_fits_m12(6201033ull, ps::kWorkspaceBytes));
    CHECK(w::d_hist_no_overlap(60u, 2048u, ps::kMaxDecodeM));
    CHECK(3u * ps::kMaxDecodeM * 2048u == 73728u);

    // ShadowHead d=3072 fits M=12 K=512 with EXL3 logits; d=4096 exceeds 140 KiB with EXL3 logits.
    CHECK(w::shadowhead_fits_qo_slot(12u, 3072u, 512u, ps::kShFlagReturnLogits | ps::kShFlagHasExl3Logits));
    CHECK(ps::shadowhead_req_bytes(12u, 3072u, 512u, ps::kShFlagHasExl3Logits) == 122944ull);
    CHECK(ps::shadowhead_rsp_bytes(12u, 512u, ps::kShFlagReturnLogits) == 24640ull);
    CHECK(!w::shadowhead_fits_qo_slot(12u, 4096u, 512u, ps::kShFlagHasExl3Logits));
    CHECK(w::shadowhead_fits_qo_slot(12u, 4096u, 512u, ps::kShFlagReturnLogits));

    // FP32 repo_slab_scan fits in 140 KiB slot only up to M=8.
    CHECK(w::repo_slab_scan_max_slot_m() == 8u);
    CHECK(ps::repo_slab_scan_rsp_bytes(8u) == 131584ull);
    CHECK(ps::repo_slab_scan_rsp_bytes(9u) == 148032ull);
    CHECK(ps::repo_slab_scan_rsp_bytes(12u) == 197376ull);
    CHECK(ps::repo_slab_scan_req_bytes(12u, true) == 111616ull);
}

static void test_validate_cmd_matrix() {
    constexpr uint64_t qsb = ps::Pro7ShmLayout::kQoSlabBytes;
    constexpr uint64_t asb = ps::Pro7ShmLayout::kAppendSlabBytes;
    constexpr uint64_t slot_b = ps::Pro7ShmLayout::kQoSlotBytes;
    constexpr uint64_t max_tok = 6201033ull;
    constexpr uint32_t caps = ps::kPro7CapShadowHead | ps::kPro7CapLiveMem | ps::kPro7CapRepoSlab5L;

    // DsaDecodeStep: M=0 rejected, 1..12 accepted, 13 rejected; last slot boundary respected.
    for (uint32_t m : {0u, 1u, 8u, 9u, 10u, 11u, 12u, 13u}) {
        ps::Pro7CmdDesc c{};
        c.seq = 1u + m;
        c.payload_offset = 63ull * slot_b; // last slot!
        c.payload_bytes = static_cast<uint32_t>(ps::decode_req_bytes(m));
        c.layer = 3u;
        c.n_tokens = m;
        c.past_len = 65536u;
        c.topk = 2048u;
        c.flags = ps::kPro7FlagCausal | ps::kPro7FlagHotPrefix;
        c.aux = 32768u;
        c.opcode = static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeStep);
        ps::sign_cmd(c);
        const bool ok = ps::validate_cmd(c, qsb, asb, max_tok, 1u, 0ull, caps, 16384u);
        CHECK(ok == (m >= 1u && m <= 12u));
        // Also validate against a single 140 KiB slot!
        c.payload_offset = 0ull;
        ps::sign_cmd(c);
        const bool ok_slot = ps::validate_cmd(c, slot_b, asb, max_tok, 1u, 0ull, caps, 16384u);
        CHECK(ok_slot == (m >= 1u && m <= 12u));
    }

    // DsaDecodeRolmR2: M=1..12 accepted in 140 KiB slot, 0 and 13 rejected.
    for (uint32_t m : {0u, 1u, 8u, 9u, 12u, 13u}) {
        ps::Pro7CmdDesc c{};
        c.seq = 100u + m;
        c.payload_offset = 0ull;
        c.payload_bytes = static_cast<uint32_t>(ps::decode_q_attn_bytes(m));
        c.layer = 7u;
        c.n_tokens = m;
        c.topk = 4096u;
        c.flags = ps::kPro7FlagLendDonor;
        c.aux = 1024u;
        c.opcode = static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeRolmR2);
        ps::sign_cmd(c);
        CHECK(ps::validate_cmd(c, slot_b, asb, max_tok, 1u, 0ull, caps, 16384u) == (m >= 1u && m <= 12u));
    }

    // ShadowHeadSparse512: n_rows=1..12 accepted, 0 and 13 rejected.
    for (uint32_t m : {0u, 1u, 8u, 9u, 12u, 13u}) {
        ps::Pro7CmdDesc c{};
        c.seq = 200u + m;
        c.payload_offset = 0ull;
        c.payload_bytes = static_cast<uint32_t>(
            ps::shadowhead_req_bytes(m, 3072u, 512u, ps::kShFlagReturnLogits | ps::kShFlagHasExl3Logits));
        c.layer = ps::kLayerAll;
        c.n_tokens = m;
        c.topk = 512u;
        c.opcode = static_cast<uint16_t>(ps::Pro7Opcode::ShadowHeadSparse512);
        ps::sign_cmd(c);
        CHECK(ps::validate_cmd(c, slot_b, asb, max_tok, 1u, 0ull, caps, 16384u) == (m >= 1u && m <= 12u));
    }

    // LiveMemSidebandLse (MemCards 3.0): M=1..12 accepted in 140 KiB slot, 0 and 13 rejected.
    for (uint32_t m : {0u, 1u, 8u, 9u, 12u, 13u}) {
        ps::Pro7CmdDesc c{};
        c.seq = 300u + m;
        c.payload_offset = 0ull;
        c.payload_bytes = static_cast<uint32_t>(ps::livemem_attn_req_bytes(m, true));
        c.layer = 3u;
        c.n_tokens = m;
        c.topk = 512u;
        c.flags = ps::kLiveMemFlagBosStripped | ps::kLiveMemFlagBcbdTombstone;
        c.opcode = static_cast<uint16_t>(ps::Pro7Opcode::LiveMemSidebandLse);
        ps::sign_cmd(c);
        CHECK(ps::validate_cmd(c, slot_b, asb, max_tok, 1u, 0ull, caps, 16384u) == (m >= 1u && m <= 12u));
    }

    // LiveMemSidebandLse (5L Repo-KV Slab, FP32 rsp): client slot bound rejects M=9..12 fail-closed.
    for (uint32_t m : {0u, 1u, 8u, 9u, 12u, 13u}) {
        ps::Pro7CmdDesc c{};
        c.seq = 400u + m;
        c.payload_offset = 0ull;
        c.payload_bytes = static_cast<uint32_t>(ps::repo_slab_scan_req_bytes(m, true));
        c.layer = 5u;
        c.n_tokens = m;
        c.topk = 1024u;
        c.flags = ps::kLiveMemFlagBosStripped | ps::kLiveMemFlagRepoKvSlab5L |
                  ps::kLiveMemFlagRepoSlabScan | ps::kLiveMemFlagBcbdTombstone;
        c.opcode = static_cast<uint16_t>(ps::Pro7Opcode::LiveMemSidebandLse);
        ps::sign_cmd(c);
        CHECK(ps::validate_repo_slab_scan(c, slot_b, 16384u) == (m >= 1u && m <= 8u));
    }
}

static void test_abi_handshake_fail_closed() {
    ps::Pro7ShmHeader hdr{};
    hdr.magic0 = ps::kShmMagic0;
    hdr.magic1 = ps::kShmMagic1;
    hdr.arena_bytes = ps::kArenaBytes;
    hdr.max_ctx = 6201033ull;
    hdr.ready_flag.store(1u, std::memory_order_relaxed);
    hdr.shutdown_flag.store(0u, std::memory_order_relaxed);

    for (uint32_t ver : {0u, 1u, 3u, 0xFFFFFFFFu}) {
        hdr.abi_ver = ver;
        CHECK(!w::verify_shm_header_abi(hdr));
    }
    hdr.abi_ver = 2u;
    CHECK(w::verify_shm_header_abi(hdr));

    // Live Pro7IpcClient connect() fail-closed test against stale v1 SHM segment.
    const std::string path = "/tmp/w143d_abi_test_" + std::to_string(::getpid()) + ".shm";
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0);
    if (fd >= 0) {
        CHECK(::ftruncate(fd, static_cast<off_t>(ps::Pro7ShmLayout::kTotalBytes)) == 0);
        void* p = ::mmap(nullptr, ps::Pro7ShmLayout::kTotalBytes,
                         PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        CHECK(p != MAP_FAILED);
        if (p != MAP_FAILED) {
            auto* sh = new (static_cast<uint8_t*>(p) + ps::Pro7ShmLayout::kHeaderOffset) ps::Pro7ShmHeader{};
            sh->magic0 = ps::kShmMagic0;
            sh->magic1 = ps::kShmMagic1;
            sh->abi_ver = 1u; // stale M=8 sidecar!
            sh->arena_bytes = ps::kArenaBytes;
            sh->max_ctx = 6201033ull;
            sh->ready_flag.store(1u, std::memory_order_release);
            sh->shutdown_flag.store(0u, std::memory_order_release);
            hf::nemochonk::pro7_ipc::Pro7IpcClient client;
            CHECK(!client.connect(path, 50u));
            CHECK(!client.connected());
            ::munmap(p, ps::Pro7ShmLayout::kTotalBytes);
        }
        ::close(fd);
        ::unlink(path.c_str());
    }
}

int main() {
    test_constants_and_slot_budget();
    test_validate_cmd_matrix();
    test_abi_handshake_fail_closed();
    std::printf("test_w143_d_pro7_m12_abi_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
