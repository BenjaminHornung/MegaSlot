// ============================================================================
// Wave-116 Track B - CPU (0% GPU) verification suite for the 5L Late-Mount Repo-KV Slab
//   nemochonk_repo_kv_slab_5l.hpp + nemochonk_repo_kv_slab_5l_http.hpp
//
//   1. kShmAbiVer == 1 opcode 0..18 ABI static_asserts + zero-ABI-break Op 18 wire proof
//   2. 5L layer mask (qo = 3..7 <-> L30, L39, L48, L57, L64)
//   3. Unstripped-BOS hard reject (KILL-1) on mount / request / wire
//   4. BC/BD Age-0 tombstone manager: 120-edit-day simulation (0 overflows, triggers)
//   5. Online-LSE side-band merge parity (<= 1e-6 vs monolithic FP64)
//   6. HBM2 budget reconciliation @500K & @2M + kLiveMemHbm2Bytes 0.707 vs 0.748 GiB
//   7. B=4 zero-copy shared slab reference counting (KILL-3 replication OOM)
//   8. HTTP control-plane bridge (disabled no-op, KILL-1 400, KILL-3 409, 404, 405)
//   9. Sidecar control-plane opt-in resolution
// ============================================================================

#include "nemochonk_repo_kv_slab_5l.hpp"
#include "nemochonk_repo_kv_slab_5l_http.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace ps = hf::pro7_sidecar;
namespace br = hf::pro7_brain;
namespace r5 = hf::nemochonk::repo_kv_slab_5l;
namespace h5 = hf::nemochonk::repo_kv_slab_5l::http;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

bool near_rel(double a, double b, double rel) {
    const double d = std::fabs(a - b);
    return d <= rel * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

// ---------------------------------------------------------------------------
// 1. ABI: kShmAbiVer == 2 (W143-D kMaxDecodeM=12 zero-layout-shift bump), opcodes 0..18 contiguous
// ---------------------------------------------------------------------------
static_assert(ps::kShmAbiVer == 2u);
static_assert(ps::kPro7MaxOpcode == 18u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::Noop) == 0u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::AppendKvChunk) == 1u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeStep) == 2u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::DsaPrefillChunk) == 3u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::ResetSeq) == 4u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::PingRttBench) == 5u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::Shutdown) == 6u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::Ep2LoadExpert) == 7u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::Ep2RunLayer) == 8u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeRolmR2) == 9u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeBatchSlots) == 10u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::ConfigureSlots) == 11u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::ShadowHeadSparse512) == 12u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::ShadowHeadAsyncAlarm) == 13u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::Ttt20GroundedStep) == 14u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::MultimodalDispatch) == 15u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::FouB4BranchScoreAndDecide) == 16u);
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::LiveMemKeyScan) == 17u);      // contract opcodes.LIVEMEM_KEY_SCAN
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::LiveMemSidebandLse) == 18u);  // contract opcodes.LIVEMEM_SIDEBAND_LSE
static_assert(br::kOpcodeTotalCount == 16u && br::kOpcodeBrainLast == 15u);       // brain-ext space untouched (0..15)

static_assert(sizeof(ps::Pro7CmdDesc) == 64u && sizeof(ps::Pro7RspDesc) == 64u);
static_assert(sizeof(ps::Pro7LiveMemAttnReqHdr) == 64u && alignof(ps::Pro7LiveMemAttnReqHdr) == 64u);
static_assert(offsetof(ps::Pro7LiveMemAttnReqHdr, checksum) == 56u);
static_assert(sizeof(ps::Pro7LiveMemCardSpan) == 16u && alignof(ps::Pro7LiveMemCardSpan) == 16u);
static_assert(sizeof(ps::Pro7BcbdTombstoneOverlay) == 512u && alignof(ps::Pro7BcbdTombstoneOverlay) == 64u);
static_assert(sizeof(ps::Pro7BcbdSpan) == 8u && offsetof(ps::Pro7BcbdTombstoneOverlay, spans) == 0u);
static_assert(sizeof(ps::Pro7LiveMemProbeReqHdr) == 64u && sizeof(ps::Pro7LiveMemProbeRsp) == 192u);
static_assert(ps::kLiveMemMaxTopKCards == 16u && ps::kBcbdMaxSpans == 64u && ps::kBcbdCompactSpanThreshold == 48u);
static_assert(ps::kLiveMemFlagRepoKvSlab5L == (1u << 2) && ps::kLiveMemFlagBcbdTombstone == (1u << 3));
static_assert(ps::kPro7CapLiveMem == (1u << 21));
static_assert(r5::kContractSchemaVersion == "engine_contract_repo_kv_slab_v1");
static_assert(r5::kActiveMegatronLayers == br::kLiveMemActiveMegatronLayers);
static_assert(r5::kLayerMask5L == 0xF8u && r5::kLayerMask5L == ps::kLiveMemActiveLayerMask);
static_assert(r5::kBytesAt500k == 802825000ull && r5::kBytesAt2m == 3211300000ull);
static_assert(br::kLiveMemHbm2Bytes == 759316480ull);
static_assert(r5::kEditSpeedup500kX > 332.9 && r5::kEditSpeedup500kX < 333.1);   // "333x" @ 500K (contract roofline)
static_assert(r5::kEditSpeedup2mX > 1331.8 && r5::kEditSpeedup2mX < 1332.0);     // 1,331.9x @ 2M (contract roofline)
static_assert(std::is_trivially_copyable_v<ps::Pro7BcbdTombstoneOverlay>);
static_assert(std::is_trivially_copyable_v<ps::Pro7LiveMemAttnReqHdr>);
static_assert(r5::kE1BrainInterContractDelta == 169231ull);

void test_abi_wire_zero_break() {
    // Op 18 wire layout is UNCHANGED: 64 + 16*16 + (512) + 8,192*M
    CHECK(ps::livemem_attn_req_bytes(1u, false) == 64u + 256u + 8192u);
    CHECK(ps::livemem_attn_req_bytes(1u, true) == 64u + 256u + 512u + 8192u);
    CHECK(ps::livemem_attn_req_bytes(4u, true) == 64u + 256u + 512u + 4u * 8192u);
    // Every opcode 0..18 maps to its capability (0 for legacy 0..11).
    for (uint16_t op = 0u; op <= 18u; ++op) {
        const uint32_t cap = ps::required_cap_for_opcode(static_cast<ps::Pro7Opcode>(op));
        if (op <= 11u) CHECK(cap == 0u);
        else CHECK(cap != 0u);
    }
    CHECK(ps::required_cap_for_opcode(ps::Pro7Opcode::LiveMemKeyScan) == ps::kPro7CapLiveMem);
    CHECK(ps::required_cap_for_opcode(ps::Pro7Opcode::LiveMemSidebandLse) == ps::kPro7CapLiveMem);
    CHECK(!br::is_brain_opcode(17u) && !br::is_brain_opcode(18u));   // brain-ext namespace untouched (0..15)

    // Build a real Op 18 request through the slab manager and validate it with the UNCHANGED validators.
    r5::SharedSlabRegistry reg;
    r5::MountRequest mr{};
    mr.repo_tokens = 500000u; mr.bos_stripped = true; mr.layer_mask = r5::kLayerMask5L;
    mr.warm = false; mr.repo_map_tokens = 1024u; mr.fingerprint = 0xABCD1234ull;
    const r5::MountResult m = reg.mount(mr);
    CHECK(m.status == r5::MountStatus::Ok && m.slab_id >= 0);
    const int32_t id = m.slab_id;
    CHECK(reg.slab(id) != nullptr && reg.slab(id)->cards.size() == (500000u + 255u) / 256u);
    r5::AttnReqInput in{};
    in.slab_id = id;
    in.selected_cards = {0u, 7u, 100u};
    in.layer_qo = 5u;
    in.m_rows = 2u;
    in.eta = 0.25f;
    in.beta_bias = -1.2f;
    auto built = r5::build_attn_request(reg, in);
    CHECK(built.first == r5::AttnReqStatus::Ok && built.second.has_value());
    if (!built.second) return;
    const r5::RepoKvSlab5lAttnRequest& req = *built.second;
    CHECK(ps::validate_livemem_attn_req_hdr(req.hdr));                       // unchanged wire validator accepts
    CHECK(req.hdr.n_cards == 3u && req.hdr.total_card_tokens == 768u);
    CHECK((req.hdr.flags & ps::kLiveMemFlagRepoKvSlab5L) != 0u);
    CHECK((req.hdr.flags & ps::kLiveMemFlagBosStripped) != 0u);
    CHECK((req.hdr.flags & ps::kLiveMemFlagBcbdTombstone) == 0u && !req.has_tomb);
    for (uint32_t i = 0u; i < 3u; ++i) CHECK((req.spans[i].flags & ps::kLiveMemFlagBosStripped) != 0u);

    // Serialization occupies exactly the existing wire size and re-parses byte-identically.
    std::vector<uint8_t> buf(static_cast<size_t>(ps::livemem_attn_req_bytes(2u, false)) + 64u, 0xEEu);
    const uint64_t n = r5::serialize_attn_request(req, nullptr, buf.data(), buf.size());
    CHECK(n == ps::livemem_attn_req_bytes(2u, false));
    ps::Pro7LiveMemAttnReqHdr back{};
    std::memcpy(&back, buf.data(), sizeof(back));
    CHECK(std::memcmp(&back, &req.hdr, sizeof(back)) == 0);
    CHECK(back.checksum == ps::splitmix64_hash_56b(&back));
    ps::Pro7LiveMemCardSpan sp3[3]{};
    std::memcpy(sp3, buf.data() + sizeof(ps::Pro7LiveMemAttnReqHdr), sizeof(sp3));
    CHECK(sp3[1].tok_offset == 7u * 256u && sp3[1].tok_len == 256u);
    CHECK(r5::serialize_attn_request(req, nullptr, buf.data(), 64u) == 0u);   // capacity guard

    // Existing validate_cmd accepts the wrapped Op 18 only with kPro7CapLiveMem advertised (fail-closed).
    const ps::Pro7CmdDesc cmd = r5::build_cmd_desc(req, 42u, 7u, 0u);
    CHECK(ps::verify_cmd(cmd) && cmd.opcode == 18u && cmd.layer == 5u && cmd.aux == 3u);
    const uint64_t qo = ps::Pro7ShmLayout::kQoSlabBytes;
    const uint64_t app = ps::Pro7ShmLayout::kAppendSlabBytes;
    CHECK(ps::validate_cmd(cmd, qo, app, 6201031ull, 1u, 0ull, ps::kPro7CapLiveMem));
    CHECK(!ps::validate_cmd(cmd, qo, app, 6201031ull, 1u, 0ull, 0u));                      // no cap => BadDesc
    CHECK(!ps::validate_cmd(cmd, qo, app, 6201031ull, 1u, 0ull, ps::kPro7CapShadowHead));  // wrong cap => BadDesc

    // Tamper checks: unstripped BOS / non-5L layer / tombstone inconsistency are rejected by the unchanged validators.
    {
        ps::Pro7LiveMemAttnReqHdr h = req.hdr;
        h.flags &= ~ps::kLiveMemFlagBosStripped;
        h.checksum = ps::splitmix64_hash_56b(&h);
        CHECK(!ps::validate_livemem_attn_req_hdr(h));
        h = req.hdr; h.layer_qo = 2u; h.checksum = ps::splitmix64_hash_56b(&h);
        CHECK(!ps::validate_livemem_attn_req_hdr(h));           // early DSA layer (L05) is not 5L
        h = req.hdr; h.n_tombstone_spans = 3u; h.checksum = ps::splitmix64_hash_56b(&h);
        CHECK(!ps::validate_livemem_attn_req_hdr(h));           // spans without the tombstone flag
        h = req.hdr; h.n_cards = 17u; h.checksum = ps::splitmix64_hash_56b(&h);
        CHECK(!ps::validate_livemem_attn_req_hdr(h));           // > 16 cards
        h = req.hdr; h.total_card_tokens = 4097u; h.checksum = ps::splitmix64_hash_56b(&h);
        CHECK(!ps::validate_livemem_attn_req_hdr(h));           // > kMaxTopK
        ps::Pro7CmdDesc c = cmd;
        c.flags &= ~ps::kLiveMemFlagBosStripped;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qo, app, 6201031ull, 1u, 0ull, ps::kPro7CapLiveMem));
    }
    // Unknown opcode 19 must fail closed even with every capability bit set.
    {
        ps::Pro7CmdDesc c = cmd;
        c.opcode = 19u;
        ps::sign_cmd(c);
        CHECK(!ps::validate_cmd(c, qo, app, 6201031ull, 1u, 0ull, 0xFFFFFFFFu));
    }
    in.selected_cards = {0u, 1u, 2u};                          // card 1 == [256,512) is the tombstoned range
    // With tombstones present the request carries the 512 B overlay and the unchanged validator still accepts it.
    CHECK(reg.tombstone(id, 256u, 512u).ok);
    built = r5::build_attn_request(reg, in);
    CHECK(built.first == r5::AttnReqStatus::Ok && built.second && built.second->has_tomb);
    if (built.second) {
        CHECK(built.second->n_tombstone_spans == 1u && built.second->hdr.total_card_tokens == 512u);
        CHECK(built.second->hdr.n_tombstone_spans == 1u);
        CHECK((built.second->hdr.flags & ps::kLiveMemFlagBcbdTombstone) != 0u);
        CHECK(ps::validate_livemem_attn_req_hdr(built.second->hdr));
        CHECK(std::memcmp(&built.second->tomb, &reg.slab(id)->tomb.overlay(), 512u) == 0);
        CHECK(ps::livemem_attn_req_bytes(2u, true) == 64u + 256u + 512u + 2u * 8192u);
    }
    // Fully tombstoned selection => no request (ErrAllDead), the caller falls back to local-only attention.
    CHECK(reg.tombstone(id, 0u, 256u).ok);     // card 0 fully dead (merges with [256,512) => [0,512))
    in.selected_cards = {0u, 1u};
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrAllDead);
}

// ---------------------------------------------------------------------------
// 2. 5L layer mask
// ---------------------------------------------------------------------------
void test_5l_mask() {
    for (uint32_t qo = 0u; qo < 16u; ++qo) CHECK(r5::is_5l_qo(qo) == (qo >= 3u && qo <= 7u));
    CHECK(r5::qo_to_megatron(3u) == 30u && r5::qo_to_megatron(4u) == 39u && r5::qo_to_megatron(5u) == 48u);
    CHECK(r5::qo_to_megatron(6u) == 57u && r5::qo_to_megatron(7u) == 64u && r5::qo_to_megatron(2u) == 0u);
    for (uint32_t L : {30u, 39u, 48u, 57u, 64u}) CHECK(r5::is_5l_megatron(L));
    for (uint32_t L : {0u, 5u, 12u, 21u, 29u, 31u, 63u, 65u}) CHECK(!r5::is_5l_megatron(L));
    CHECK(r5::is_early_dsa_layer(5u) && r5::is_early_dsa_layer(12u) && r5::is_early_dsa_layer(21u) && !r5::is_early_dsa_layer(30u));
    uint32_t qo = 99u;
    CHECK(r5::megatron_to_qo(48u, qo) && qo == 5u);
    CHECK(!r5::megatron_to_qo(47u, qo));
    // Every non-empty subset of 0xF8 is a valid 5L mask (31 of them); anything with another bit is not.
    uint32_t n_ok = 0u;
    for (uint32_t mask = 0u; mask < 512u; ++mask) {
        const bool expect = (mask != 0u) && ((mask & ~0xF8u) == 0u);
        CHECK(r5::is_5l_layer_mask(mask) == expect);
        n_ok += expect ? 1u : 0u;
    }
    CHECK(n_ok == 31u);
    CHECK(r5::layer_mask_popcount(0xF8u) == 5u);
    CHECK(r5::kLateDsaWideresEnergyPct == 99.62 && r5::kHbm2SavingsVs8lPct == 37.5);
    CHECK(r5::kAge0TombstoneSafe && r5::kBosStripEnforced && r5::kChunkIndependentEnforced);
    CHECK(r5::kMode == "5L_late_warmup" && r5::kQuadAlignTokens == 1024u && r5::kWarmupRepoMapTokens == 1024u);
    CHECK(r5::align_quad_tokens(1u) == 1024u && r5::align_quad_tokens(1024u) == 1024u && r5::align_quad_tokens(1025u) == 2048u);
    // Exact byte arithmetic: 1,605.65 = 32,113/20 and 2,569.04 = 256,904/100, both ceil-exact, no FP drift.
    CHECK(r5::bytes_5l_exact(1u) == 1606u && r5::bytes_5l_exact(20u) == 32113u && r5::bytes_5l_exact(21u) == 33719u);
    CHECK(r5::bytes_8l_exact(1u) == 2570u && r5::bytes_8l_exact(100u) == 256904u);
    CHECK(r5::bytes_5l_exact(500000u) == 802825000ull && r5::bytes_5l_exact(2000000u) == 3211300000ull);
    CHECK(r5::bytes_8l_exact(2000000u) == 5138080000ull);
    for (uint64_t t : {1u, 19u, 1023u, 1024u, 65536u, 500000u, 2000000u, 6201031u}) {
        CHECK(static_cast<double>(r5::bytes_5l_exact(t)) >= static_cast<double>(t) * 1605.65 - 1e-6);
        CHECK(static_cast<double>(r5::bytes_5l_exact(t)) < static_cast<double>(t) * 1605.65 + 1.0);
        {
            const int64_t diff = static_cast<int64_t>(r5::bytes_8l_exact(t) * 5u) - static_cast<int64_t>(r5::bytes_5l_exact(t) * 8u);
            CHECK(diff >= -40 && diff <= 40);                        // 8L/5L == 8/5 up to the two independent ceils
            if (t % 20u == 0u) CHECK(diff == 0);                     // exact when both are whole bytes
        }
    }
    CHECK(r5::bytes_5l_cacheline(2000000u) == 3211300032ull);           // 64 B cache-line aligned allocator view
    CHECK(r5::bytes_5l_cacheline(2000000u) % 64u == 0u && r5::bytes_5l_cacheline(2000000u) >= r5::kBytesAt2m);
}

// ---------------------------------------------------------------------------
// 3. Unstripped-BOS hard reject (KILL-1: naive cold mount + unstripped BOS)
// ---------------------------------------------------------------------------
void test_unstripped_bos_hard_reject() {
    r5::MountRequest r{};
    r.repo_tokens = 500000u; r.layer_mask = r5::kLayerMask5L; r.fingerprint = 1u; r.repo_map_tokens = 4096u;
    // Cold + unstripped => KILL-1
    r.bos_stripped = false; r.warm = false;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectColdUnstrippedBos);
    CHECK(r5::mount_status_name(r5::validate_mount(r)) == "reject_cold_unstripped_bos");
    // Warm + unstripped => still rejected (never silently accepted)
    r.warm = true;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectUnstrippedBosWarm);
    // The BOS guard fires BEFORE any other gate.
    r.warm = false; r.layer_mask = 0u; r.repo_tokens = 0u; r.fingerprint = 0u;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectColdUnstrippedBos);
    // Stripped => the other gates apply
    r.bos_stripped = true;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectBadLayerMask);
    r.layer_mask = r5::kLayerMask5L;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectBadTokens);
    r.repo_tokens = 500000u;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectStaleFingerprint);
    r.fingerprint = 9u;
    r.repo_map_tokens = 10u;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectTooEarly);   // cold mount needs the 1,024-token repo map
    r.repo_map_tokens = 1024u;
    CHECK(r5::validate_mount(r) == r5::MountStatus::Ok);
    r.warm = true; r.repo_map_tokens = 0u;                            // warm remount skips the late-mount gate
    CHECK(r5::validate_mount(r) == r5::MountStatus::Ok);
    r.warm = false; r.repo_tokens = r5::kMaxRepoTokens + 1u;
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectBadTokens);
    r.repo_tokens = 500000u; r.layer_mask = 0x08u | (1u << 0);          // L30 + early L05 bit
    CHECK(r5::validate_mount(r) == r5::MountStatus::RejectBadLayerMask);

    // Registry refuses to allocate anything for an unstripped mount.
    r5::SharedSlabRegistry reg;
    r.layer_mask = r5::kLayerMask5L; r.bos_stripped = false; r.repo_map_tokens = 4096u;
    const r5::MountResult m = reg.mount(r);
    CHECK(m.status == r5::MountStatus::RejectUnstrippedBosWarm || m.status == r5::MountStatus::RejectColdUnstrippedBos);
    CHECK(m.slab_id < 0 && reg.live_slabs() == 0u && reg.shared_bytes_in_use() == 0u);

    // Request builder: a card lacking the BOS-stripped flag is a hard reject and produces no wire bytes.
    r.bos_stripped = true;
    const int32_t id = reg.mount(r).slab_id;
    CHECK(id >= 0);
    r5::AttnReqInput in{};
    in.slab_id = id; in.selected_cards = {1u, 2u}; in.card_bos_stripped = false;
    auto bad = r5::build_attn_request(reg, in);
    CHECK(bad.first == r5::AttnReqStatus::ErrUnstrippedBos && !bad.second.has_value());
    in.card_bos_stripped = true;
    in.layer_qo = 0u;
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadLayerQo);
    in.layer_qo = 3u; in.m_rows = ps::kMaxDecodeM + 1u;
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadM);
    in.m_rows = 1u; in.eta = 2.5f;
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadEta);
    in.eta = std::numeric_limits<float>::quiet_NaN();
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadEta);
    in.eta = 0.5f; in.beta_bias = std::numeric_limits<float>::infinity();
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadBetaBias);
    in.beta_bias = 0.0f;
    in.selected_cards = {0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u,14u,15u,16u};
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrTooManyTokens);   // 17 cards
    in.selected_cards = {1954u};                                                           // card id beyond 1,954 cards
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadCard);
    in.selected_cards = {};
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrTooManyTokens);   // empty selection
    in.slab_id = 7;
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadSlab);
    in.slab_id = 99;
    CHECK(r5::build_attn_request(reg, in).first == r5::AttnReqStatus::ErrBadSlab);
    // 16 x 256 = 4,096 = kMaxTopK exactly: accepted.
    in.slab_id = id; in.selected_cards = {0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u,14u,15u};
    auto ok = r5::build_attn_request(reg, in);
    CHECK(ok.first == r5::AttnReqStatus::Ok && ok.second && ok.second->hdr.total_card_tokens == 4096u);
    CHECK(ok.second && ps::validate_livemem_attn_req_hdr(ok.second->hdr));
}

// ---------------------------------------------------------------------------
// 4. BC/BD Age-0 tombstone manager
// ---------------------------------------------------------------------------
struct SimStats {
    uint32_t max_spans = 0u;
    uint64_t compactions = 0u;
    uint64_t span_triggers = 0u;
    uint64_t ratio_triggers = 0u;
    uint64_t forced = 0u;
    bool     invariants_always = true;
    bool     overflow = false;
    uint64_t rejects = 0u;
    uint64_t dead_end = 0u;
};

SimStats run_edit_day(uint64_t repo_tokens, uint32_t n_edits, uint32_t edit_len, uint64_t seed, r5::BcbdThresholds th) {
    SimStats st{};
    r5::Age0TombstoneManager tm(repo_tokens, true, th);
    std::mt19937_64 rng(seed);
    for (uint32_t e = 0u; e < n_edits; ++e) {
        const uint64_t cur = tm.repo_tokens();
        const uint64_t len = std::min<uint64_t>(edit_len, cur);
        std::uniform_int_distribution<uint64_t> pos(0u, cur - len);
        const uint64_t s = pos(rng);
        const r5::TombstoneInsertResult r = tm.insert(static_cast<uint32_t>(s), static_cast<uint32_t>(s + len));
        if (!r.ok) { ++st.rejects; continue; }
        st.max_spans = std::max(st.max_spans, r.spans_after);
        st.invariants_always = st.invariants_always && tm.invariants_ok() && r.spans_after <= 64u;
        st.overflow = st.overflow || (tm.n_spans() > 64u) || (r.spans_after > 64u);
        if (r.compacted) {
            ++st.compactions;
            if (std::strcmp(r.compact_trigger, "span_threshold") == 0) ++st.span_triggers;
            else if (std::strcmp(r.compact_trigger, "dead_ratio") == 0) ++st.ratio_triggers;
            else if (std::strcmp(r.compact_trigger, "forced_full") == 0) ++st.forced;
            // Threshold triggers compact AFTER the insert (0 spans); forced_full compacts BEFORE it (1 span).
            st.invariants_always = st.invariants_always && tm.invariants_ok() &&
                                   tm.n_spans() <= ((std::strcmp(r.compact_trigger, "forced_full") == 0) ? 1u : 0u);
        }
    }
    st.dead_end = tm.dead_tokens();
    return st;
}

void test_tombstone_basic_and_merge() {
    r5::Age0TombstoneManager tm(1000u);
    CHECK(tm.n_spans() == 0u && tm.dead_tokens() == 0u && tm.dead_ratio() == 0.0 && tm.invariants_ok());
    CHECK(!tm.is_tombstoned(0u) && !tm.is_tombstoned(999u));
    // Invalid inserts
    CHECK(std::strcmp(tm.insert(10u, 10u).reject, "reversed") == 0);
    CHECK(std::strcmp(tm.insert(20u, 10u).reject, "reversed") == 0);
    CHECK(std::strcmp(tm.insert(990u, 1001u).reject, "out_of_range") == 0);
    CHECK(tm.n_spans() == 0u);
    // Insert / membership / adjacency merge / overlap merge / containment merge
    auto r1 = tm.insert(100u, 140u);
    CHECK(r1.ok && !r1.merged_with_existing && tm.n_spans() == 1u);
    CHECK(tm.is_tombstoned(100u) && tm.is_tombstoned(139u) && !tm.is_tombstoned(99u) && !tm.is_tombstoned(140u));
    auto r2 = tm.insert(140u, 160u);                       // adjacent on the right => merges
    CHECK(r2.ok && r2.merged_with_existing && tm.n_spans() == 1u && tm.span(0u).start_tok == 100u && tm.span(0u).end_tok == 160u);
    auto r3 = tm.insert(90u, 100u);                        // adjacent on the left => merges
    CHECK(r3.ok && r3.merged_with_existing && tm.n_spans() == 1u && tm.span(0u).start_tok == 90u);
    auto r4 = tm.insert(150u, 170u);                       // overlap => merges
    CHECK(r4.ok && r4.merged_with_existing && tm.n_spans() == 1u && tm.span(0u).end_tok == 170u);
    auto r5i = tm.insert(95u, 105u);                       // contained => merges, no growth
    CHECK(r5i.ok && r5i.merged_with_existing && tm.n_spans() == 1u && tm.dead_tokens() == 80u);
    CHECK(tm.insert(300u, 320u).ok && tm.insert(500u, 510u).ok && tm.n_spans() == 3u);   // sorted insert in the middle
    CHECK(tm.span(1u).start_tok == 300u && tm.span(2u).start_tok == 500u);
    CHECK(tm.insert(315u, 505u).ok && tm.n_spans() == 2u);  // bridges two spans => [300,510)
    CHECK(tm.span(1u).start_tok == 300u && tm.span(1u).end_tok == 510u && tm.invariants_ok());
    CHECK(tm.merge() == 2u && tm.invariants_ok() && tm.dead_tokens() == 290u);
    // Exact overlay is the 512 B POD used by the device kernel; the device membership test agrees.
    CHECK(sizeof(tm.overlay()) == 512u);
    for (uint32_t t = 0u; t < 1000u; ++t) {
        CHECK(ps::bcbd_is_tombstoned(tm.overlay(), tm.n_spans(), t) == tm.is_tombstoned(t));
    }
    CHECK(tm.is_tombstoned(305u) && !tm.is_tombstoned(299u));
}

void test_tombstone_compaction_and_forced_full() {
    r5::Age0TombstoneManager tm(100000u);
    CHECK(tm.compact("manual").triggered == false);        // nothing dead => no-op
    CHECK(tm.insert(0u, 1000u).ok);
    const r5::CompactionResult c = tm.compact("manual");
    CHECK(c.triggered && c.tokens_before == 100000u && c.tokens_after == 99000u);
    CHECK(c.dead_tokens_before == 1000u && c.freed_bytes == r5::bytes_5l_exact(1000u));
    CHECK(tm.n_spans() == 0u && tm.repo_tokens() == 99000u && tm.rebase_epoch() == 1u && tm.compactions() == 1u);
    CHECK(tm.dead_ratio() == 0.0 && tm.invariants_ok());
    CHECK(tm.insert(98995u, 99000u).ok);                   // new coordinates are valid after the rebase
    CHECK(std::strcmp(tm.insert(98995u, 99001u).reject, "out_of_range") == 0);

    // dead_ratio trigger: 6 x 25,000 on 500K reaches exactly 0.30 on the 6th insert.
    r5::Age0TombstoneManager dr(500000u);
    for (uint32_t i = 0u; i < 5u; ++i) {
        const auto r = dr.insert(i * 25000u, (i + 1u) * 25000u);
        CHECK(r.ok && !r.compacted);
    }
    CHECK(dr.n_spans() == 1u && dr.span(0u).end_tok == 125000u && std::fabs(dr.dead_ratio() - 0.25) < 1e-12);   // adjacent spans coalesced
    {
        const char* trig = "";
        CHECK(!dr.should_compact(trig));
        const auto r = dr.insert(125000u, 150000u);
        CHECK(r.ok && r.compacted && std::strcmp(r.compact_trigger, "dead_ratio") == 0);
        CHECK(dr.repo_tokens() == 350000u && dr.n_spans() == 0u);
    }

    // span_threshold trigger: 48 disjoint 10-token spans on 500K (ratio 0.00096) compacts at the 48th.
    r5::Age0TombstoneManager st(500000u);
    for (uint32_t i = 0u; i < 47u; ++i) {
        const auto r = st.insert(i * 20u, i * 20u + 10u);
        CHECK(r.ok && !r.compacted);
    }
    CHECK(st.n_spans() == 47u);
    {
        const auto r = st.insert(47u * 20u, 47u * 20u + 10u);
        CHECK(r.ok && r.compacted && std::strcmp(r.compact_trigger, "span_threshold") == 0);
        CHECK(st.repo_tokens() == 500000u - 480u && st.n_spans() == 0u);
    }

    // forced_full: with the span threshold lifted ABOVE the hard limit, 65 disjoint (non-adjacent,
    // 8-token spans on a 16-token grid) spans never exceed 64.
    r5::BcbdThresholds th65{};
    th65.span_threshold = 65u;
    r5::Age0TombstoneManager ff(100000u, true, th65);
    uint32_t max_seen = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const auto r = ff.insert(i * 16u, i * 16u + 8u);
        CHECK(r.ok && !r.compacted && ff.invariants_ok());
        max_seen = std::max(max_seen, r.spans_after);
    }
    CHECK(max_seen == 64u && ff.n_spans() == 64u && ff.dead_ratio() < 0.30);
    const auto r65 = ff.insert(64u * 16u, 64u * 16u + 8u);   // table full, no merge possible
    CHECK(r65.ok && r65.compacted && std::strcmp(r65.compact_trigger, "forced_full") == 0);
    CHECK(ff.n_spans() == 1u && ff.repo_tokens() == 100000u - 512u && ff.invariants_ok());
    // A 65th insert that MERGES into an existing span never needs the forced path.
    r5::Age0TombstoneManager fm(100000u, true, th65);
    for (uint32_t i = 0u; i < 64u; ++i) fm.insert(i * 16u, i * 16u + 8u);
    const auto rm = fm.insert(16u, 24u);                     // exact duplicate of span #1
    CHECK(rm.ok && rm.merged_with_existing && !rm.compacted && fm.n_spans() == 64u);
    // Stale coordinates after a forced rebase fail closed.
    r5::Age0TombstoneManager ff2(100000u, true, th65);
    for (uint32_t i = 0u; i < 64u; ++i) ff2.insert(i * 16u, i * 16u + 8u);
    CHECK(ff2.n_spans() == 64u);
    const auto stale = ff2.insert(99990u, 100000u);          // valid before the rebase, out of range after
    CHECK(!stale.ok && stale.compacted && std::strcmp(stale.reject, "stale_after_rebase") == 0);
    CHECK(ff2.n_spans() == 0u && ff2.repo_tokens() == 99488u);
}

void test_120_edit_day_simulation() {
    // Scenario A: 500K slab, 120 edits x 1,500 tokens (contract roofline edit_tokens), random positions.
    // Only span_threshold compactions fire (48 spans about every 48 disjoint edits); 0 overflows.
    for (uint64_t seed : {1u, 2u, 3u, 116u}) {
        const SimStats a = run_edit_day(500000u, 120u, 1500u, seed, r5::BcbdThresholds{});
        CHECK(a.overflow == false && a.invariants_always);
        CHECK(a.max_spans <= 48u);
        CHECK(a.compactions >= 1u && a.compactions == a.span_triggers);   // ~48 disjoint edits per rebase
        std::printf("  [W116-B] 500K x 120 edits x 1,500 tok (seed %llu): compactions=%llu span=%llu ratio=%llu forced=%llu max_spans=%u\n",
                    (unsigned long long)seed, (unsigned long long)a.compactions, (unsigned long long)a.span_triggers,
                    (unsigned long long)a.ratio_triggers, (unsigned long long)a.forced, a.max_spans);
        CHECK(a.rejects == 0u);
    }
    // Scenario B: 2M slab, 120 x 1,500 (ratio 0.09 => never dead_ratio).
    for (uint64_t seed : {11u, 12u}) {
        const SimStats b = run_edit_day(2000000u, 120u, 1500u, seed, r5::BcbdThresholds{});
        CHECK(b.overflow == false && b.invariants_always && b.max_spans <= 48u);
        CHECK(b.compactions >= 1u && b.ratio_triggers == 0u && b.rejects == 0u);
    }
    // Scenario C: 500K, 120 big edits x 25,000: dead ratio hits 0.30 long before 48 spans.
    {
        const SimStats c = run_edit_day(500000u, 120u, 25000u, 7u, r5::BcbdThresholds{});
        CHECK(c.overflow == false && c.invariants_always && c.compactions >= 1u && c.ratio_triggers >= 1u);
    }
    // Scenario D: 500K, 120 tiny edits x 8 tokens: exactly 2 span-threshold compactions (at edit 48 and 96).
    {
        const SimStats d = run_edit_day(500000u, 120u, 8u, 3u, r5::BcbdThresholds{});
        CHECK(d.overflow == false && d.invariants_always && d.compactions == 2u && d.span_triggers == 2u);
    }
    // Scenario E: span threshold above the hard limit (65) over 120 x 500-token edits: the forced_full
    // path fires at the 65th disjoint edit and the table still never exceeds 64 spans.
    {
        r5::BcbdThresholds th65{};
        th65.span_threshold = 65u;
        th65.dead_ratio = 10.0;                              // disable the ratio trigger
        const SimStats e = run_edit_day(500000u, 120u, 500u, 5u, th65);
        CHECK(e.overflow == false && e.invariants_always && e.max_spans <= 64u);
        CHECK(e.forced >= 1u && e.forced + e.span_triggers == e.compactions);
    }
}

// ---------------------------------------------------------------------------
// 5. Online-LSE side-band merge parity
// ---------------------------------------------------------------------------
struct PartOut {
    std::vector<float> o;    // [H][D]
    std::vector<float> lse;  // [H]
};

// Exact single-part softmax attention in FP64 over L tokens; `bias` is added to logits of tokens >= bias_from.
PartOut attention_part(const std::vector<float>& q, const std::vector<float>& K, const std::vector<float>& V,
                       size_t L, size_t H, size_t D, double scale, double bias, size_t bias_from,
                       const std::vector<uint8_t>* alive, size_t alive_base) {
    PartOut out{};
    out.o.assign(H * D, 0.0f);
    out.lse.assign(H, -std::numeric_limits<float>::infinity());
    std::vector<double> logits(L);
    for (size_t h = 0u; h < H; ++h) {
        double mx = -std::numeric_limits<double>::infinity();
        bool any = false;
        for (size_t t = 0u; t < L; ++t) {
            if (alive && !(*alive)[alive_base + t]) { logits[t] = -std::numeric_limits<double>::infinity(); continue; }
            double s = 0.0;
            for (size_t d = 0u; d < D; ++d) s += static_cast<double>(q[h * D + d]) * static_cast<double>(K[t * D + d]);
            logits[t] = s * scale + ((t >= bias_from) ? bias : 0.0);
            mx = std::max(mx, logits[t]);
            any = true;
        }
        if (!any) continue;
        double sum = 0.0;
        std::vector<double> acc(D, 0.0);
        for (size_t t = 0u; t < L; ++t) {
            if (!std::isfinite(logits[t])) continue;
            const double w = std::exp(logits[t] - mx);
            sum += w;
            for (size_t d = 0u; d < D; ++d) acc[d] += w * static_cast<double>(V[t * D + d]);
        }
        out.lse[h] = static_cast<float>(mx + std::log(sum));
        for (size_t d = 0u; d < D; ++d) out.o[h * D + d] = static_cast<float>(acc[d] / sum);
    }
    return out;
}

void test_online_lse_parity() {
    constexpr size_t H = 16u;   // kQHeads
    constexpr size_t D = 256u;  // kHeadDim
    constexpr size_t L_loc = 512u;           // private tail (B slot) tokens
    constexpr size_t L_rem = 3u * 256u;      // 3 slab cards x 256 tokens
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::mt19937 rng(11618u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> q(H * D), k_loc(L_loc * D), v_loc(L_loc * D), k_rem(L_rem * D), v_rem(L_rem * D);
    for (float& x : q) x = nd(rng);
    for (float& x : k_loc) x = nd(rng);
    for (float& x : v_loc) x = nd(rng);
    for (float& x : k_rem) x = nd(rng);
    for (float& x : v_rem) x = nd(rng);

    // Age-0 tombstones on the remote slab: card 1 has [64,192) dead, card 2 fully dead.
    // Cards live in [0, 768) of a 500K-token slab: 384 dead tokens stay far below the 30% compaction
    // trigger (a 768-token slab would compact at 50% and wipe the overlay, which is correct behaviour).
    r5::Age0TombstoneManager tm(500000u);
    CHECK(tm.insert(256u + 64u, 256u + 192u).ok);
    CHECK(tm.insert(512u, 768u).ok);
    std::vector<uint8_t> alive(L_rem, 0u);
    for (size_t t = 0u; t < L_rem; ++t) alive[t] = tm.is_tombstoned(static_cast<uint32_t>(t)) ? 0u : 1u;
    size_t n_live = 0u;
    for (uint8_t a : alive) n_live += a;
    CHECK(n_live == 256u + 128u);
    // Monolithic FP64 reference data: [local || live remote].
    std::vector<float> K(L_loc * D + n_live * D), V(L_loc * D + n_live * D);
    std::copy(k_loc.begin(), k_loc.end(), K.begin());
    std::copy(v_loc.begin(), v_loc.end(), V.begin());
    size_t w = L_loc;
    for (size_t t = 0u; t < L_rem; ++t) {
        if (!alive[t]) continue;
        std::copy(k_rem.begin() + t * D, k_rem.begin() + (t + 1u) * D, K.begin() + w * D);
        std::copy(v_rem.begin() + t * D, v_rem.begin() + (t + 1u) * D, V.begin() + w * D);
        ++w;
    }
    CHECK(w == L_loc + n_live);

    struct Case { float beta_bias, eta; };
    const Case cases[] = {{0.0f, 0.0f}, {-1.2f, 0.0f}, {0.0f, 0.75f}, {-1.2f, 1.5f}, {2.0f, 0.25f}, {-3.3f, 2.0f}};
    double worst_o = 0.0, worst_lse = 0.0;
    // Common LSE offset: the merge is invariant under a shared shift of both inputs, so the
    // <= 1e-6 gate is evaluated at |lse| ~ 1 where float rounding (~6e-8) cannot mask an error.
    const double c_off = std::log(static_cast<double>(L_loc + n_live));
    for (const Case& cs : cases) {
        const double lse_shift = static_cast<double>(cs.beta_bias) - static_cast<double>(cs.eta);
        PartOut loc = attention_part(q, k_loc, v_loc, L_loc, H, D, scale, 0.0, 0u, nullptr, 0u);
        for (float& v : loc.lse) v -= static_cast<float>(c_off);
        PartOut merged = loc;   // running (online) merge state, starts as the local part
        for (size_t c = 0u; c < 3u; ++c) {
            std::vector<float> kc(k_rem.begin() + c * 256u * D, k_rem.begin() + (c + 1u) * 256u * D);
            std::vector<float> vc(v_rem.begin() + c * 256u * D, v_rem.begin() + (c + 1u) * 256u * D);
            PartOut rem = attention_part(q, kc, vc, 256u, H, D, scale, 0.0, 0u, &alive, c * 256u);
            for (float& v : rem.lse) if (std::isfinite(v)) v -= static_cast<float>(c_off);
            r5::apply_sideband_lse_shift(rem.lse.data(), H, cs.beta_bias, cs.eta);   // device parity (LSE shift)
            // lse(logits + shift) == lse(logits) + shift  (the kernel's merge equivalence)
            PartOut rem_biased = attention_part(q, kc, vc, 256u, H, D, scale, lse_shift, 0u, &alive, c * 256u);
            for (float& v : rem_biased.lse) if (std::isfinite(v)) v -= static_cast<float>(c_off);
            for (size_t h = 0u; h < H; ++h) {
                if (c == 2u) {
                    CHECK(!std::isfinite(rem.lse[h]));                 // fully dead card keeps the -inf sentinel
                    CHECK(r5::is_empty_lse(rem.lse[h]));
                } else {
                    CHECK(std::fabs(static_cast<double>(rem.lse[h]) - static_cast<double>(rem_biased.lse[h])) <= 1e-5);
                }
            }
            PartOut next{};
            next.o.assign(H * D, 0.0f);
            next.lse.assign(H, 0.0f);
            r5::merge_sideband_lse_f32(merged.o.data(), merged.lse.data(), rem.o.data(), rem.lse.data(),
                                       next.o.data(), next.lse.data(), H, D);
            merged = next;
        }
        PartOut ref = attention_part(q, K, V, L_loc + n_live, H, D, scale, lse_shift, L_loc, nullptr, 0u);
        for (float& v : ref.lse) v -= static_cast<float>(c_off);
        for (size_t h = 0u; h < H; ++h) {
            worst_lse = std::max(worst_lse, std::fabs(static_cast<double>(merged.lse[h]) - static_cast<double>(ref.lse[h])));
            for (size_t d = 0u; d < D; ++d) {
                worst_o = std::max(worst_o, std::fabs(static_cast<double>(merged.o[h * D + d]) - static_cast<double>(ref.o[h * D + d])));
            }
        }
    }
    CHECK(worst_o <= 1e-6);
    CHECK(worst_lse <= 1e-6);
    std::printf("  [W116-B] online-LSE parity over 6 (beta_bias, eta) cases: max|dO|=%.3e max|dLSE|=%.3e\n", worst_o, worst_lse);

    // Empty remote (every card dead) => the merge is an exact passthrough of the local part.
    {
        const PartOut loc = attention_part(q, k_loc, v_loc, L_loc, H, D, scale, 0.0, 0u, nullptr, 0u);
        std::vector<float> ro(H * D, 0.0f), rl(H, -std::numeric_limits<float>::infinity());
        r5::apply_sideband_lse_shift(rl.data(), H, -1.2f, 0.0f);        // sentinel untouched by the shift
        PartOut out{};
        out.o.assign(H * D, 0.0f); out.lse.assign(H, 0.0f);
        r5::merge_sideband_lse_f32(loc.o.data(), loc.lse.data(), ro.data(), rl.data(), out.o.data(), out.lse.data(), H, D);
        CHECK(out.o == loc.o && out.lse == loc.lse);
        for (float v : rl) CHECK(r5::is_empty_lse(v));
        // gfx906 -FLT_MAX empty sentinel is also recognised.
        std::fill(rl.begin(), rl.end(), -3.402823466e+38f);
        r5::merge_sideband_lse_f32(loc.o.data(), loc.lse.data(), ro.data(), rl.data(), out.o.data(), out.lse.data(), H, D);
        CHECK(out.o == loc.o && out.lse == loc.lse);
    }
    // Empty local => passthrough of the remote part; both empty => zeros + -inf.
    {
        const PartOut rem = attention_part(q, k_rem, v_rem, 256u, H, D, scale, 0.0, 0u, nullptr, 0u);
        std::vector<float> lo(H * D, 0.0f), ll(H, -std::numeric_limits<float>::infinity());
        PartOut out{};
        out.o.assign(H * D, 0.0f); out.lse.assign(H, 0.0f);
        r5::merge_sideband_lse_f32(lo.data(), ll.data(), rem.o.data(), rem.lse.data(), out.o.data(), out.lse.data(), H, D);
        CHECK(out.o == rem.o && out.lse == rem.lse);
        std::vector<float> re(H, -std::numeric_limits<float>::infinity());
        r5::merge_sideband_lse_f32(lo.data(), ll.data(), nullptr, re.data(), out.o.data(), out.lse.data(), H, D);
        for (float v : out.o) CHECK(v == 0.0f);
        for (float v : out.lse) CHECK(!std::isfinite(v));
        // Row-wise: only row 3 is empty on the remote side; other rows still merge.
        std::vector<float> rl3 = rem.lse;
        rl3[3] = -std::numeric_limits<float>::infinity();
        r5::merge_sideband_lse_f32(rem.o.data(), rem.lse.data(), rem.o.data(), rl3.data(), out.o.data(), out.lse.data(), H, D);
        CHECK(out.lse[3] == rem.lse[3]);
        for (size_t h = 0u; h < H; ++h) {
            if (h == 3u) continue;
            CHECK(out.lse[h] >= rem.lse[h]);                           // merging a part with itself raises the LSE
        }
        // Null guards.
        r5::merge_sideband_lse_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, D);
        r5::apply_sideband_lse_shift(nullptr, H, 1.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// 6. HBM2 budget reconciliation (contract entries @500K / @2M) + kLiveMemHbm2Bytes
// ---------------------------------------------------------------------------
void test_hbm2_budget_reconciliation() {
    // --- the three contract entries of engine_contract_repo_kv_slab_v1.json (repo_kv_slab.*) ---
    const r5::Hbm2Plan p5 = r5::plan_hbm2_contract_5l_shared(r5::kTokens2m);
    CHECK(p5.shared_zero_copy && std::strcmp(p5.layers, "5L") == 0 && p5.batch_size == 4u && p5.slab_copies == 1u);
    CHECK(near_rel(p5.bytes_per_tok, 1605.65, 1e-12));
    CHECK(near_rel(p5.slab_bytes, 3211300000.0, 1e-12));
    CHECK(near_rel(p5.overlay_bytes, 2048.0, 1e-12));
    CHECK(near_rel(p5.private_tail_bytes, 105227878.4, 1e-12));
    CHECK(near_rel(p5.kv_and_overlay_bytes, 3316529926.4, 1e-12));
    CHECK(near_rel(p5.e1_brain_bytes, 4203699241.0, 1e-12));
    CHECK(near_rel(p5.fixed_bytes, 712297677.0, 1e-12));
    CHECK(near_rel(p5.total_bytes, 8232526844.4, 1e-12));
    CHECK(p5.fits_pro7_arena && p5.fits_alloc);
    CHECK(near_rel(p5.headroom_gib, 7.8328619036823515, 1e-9));
    CHECK(near_rel(p5.slab_gib, 2.990756183862686, 1e-9));
    CHECK(near_rel(p5.kv_and_overlay_gib, 3.0887591898441316, 1e-9));
    CHECK(near_rel(p5.total_gib, 7.6671380963176485, 1e-9));
    CHECK(p5.slab_alloc_bytes >= 3211300000ull && p5.slab_alloc_bytes - 3211300000ull < 64u);

    const r5::Hbm2Plan p8 = r5::plan_hbm2_contract_8l_shared(r5::kTokens2m);
    CHECK(near_rel(p8.slab_bytes, 5138080000.0, 1e-12));
    CHECK(near_rel(p8.private_tail_bytes, 168364605.44, 1e-12));
    CHECK(near_rel(p8.kv_and_overlay_bytes, 5306446653.44, 1e-12));
    CHECK(near_rel(p8.total_bytes, 10222443571.439999, 1e-12));
    CHECK(near_rel(p8.headroom_gib, 5.979607534185053, 1e-9));
    CHECK(near_rel(p8.slab_gib, 4.785209894180298, 1e-9));
    CHECK(p8.fits_pro7_arena && p8.fits_alloc);

    const r5::Hbm2Plan pk = r5::plan_hbm2_contract_8l_unshared_kill3(r5::kTokens2m);
    CHECK(pk.slab_copies == 4u && near_rel(pk.slab_bytes, 5138080000.0, 1e-12));   // per-copy slab, 4 replicas
    CHECK(pk.slab_replicated_alloc_bytes == 4u * pk.slab_alloc_bytes);
    CHECK(near_rel(pk.kv_and_overlay_bytes, 20552320000.0, 1e-12)); // 4 replicas
    CHECK(pk.e1_brain_bytes == 0.0 && pk.overlay_bytes == 0.0 && pk.private_tail_bytes == 0.0);
    CHECK(near_rel(pk.total_bytes, 21264617677.0, 1e-12));
    CHECK(near_rel(pk.headroom_gib, -4.304218483157456, 1e-9));
    CHECK(!pk.fits_pro7_arena && !pk.fits_alloc);                  // KILL-3: unshared B=4 2M 8L replication OOM

    // 37.5% HBM2 savings 5L vs 8L (1 - 5/8) on the slab and on the private tails.
    CHECK(near_rel(1.0 - p5.slab_bytes / p8.slab_bytes, 0.375, 1e-12));
    CHECK(near_rel(1.0 - p5.private_tail_bytes / p8.private_tail_bytes, 0.375, 1e-12));
    CHECK(near_rel(p5.total_bytes / p8.total_bytes, 8232526844.4 / 10222443571.439999, 1e-12));

    // --- @500K (the plan's "0.748 GiB @ 500K"): slab 802,825,000 B, total 5,624,051,844.4 B ---
    const r5::Hbm2Plan p500 = r5::plan_hbm2_contract_5l_shared(r5::kTokens500k);
    CHECK(near_rel(p500.slab_bytes, 802825000.0, 1e-12));
    CHECK(near_rel(p500.slab_gib, 802825000.0 / 1073741824.0, 1e-12));
    CHECK(near_rel(p500.total_bytes, 5824051844.4, 1e-12));
    CHECK(p500.fits_pro7_arena && p500.fits_alloc);
    CHECK(near_rel(p500.headroom_gib, 15.5 - 5824051844.4 / 1073741824.0, 1e-9));
    // B=4 private tail model: 4 x 16,384 tokens x 1,605.65 B == 105,227,878.4 B
    CHECK(near_rel(4.0 * 16384.0 * 1605.65, 105227878.4, 1e-12));
    CHECK(p500.overlay_alloc_bytes == 2048u && p500.slab_alloc_bytes == 802825024ull);

    // --- the kLiveMemHbm2Bytes mismatch: 0.707 GiB (fixed LiveMem module) vs 0.748 GiB (slab @500K) ---
    const r5::LivememHbm2Reconciliation rec = r5::reconcile_livemem_hbm2();
    CHECK(rec.livemem_module_bytes == 759316480ull && rec.slab_500k_bytes == 802825000ull && rec.slab_2m_bytes == 3211300000ull);
    CHECK(rec.delta_500k_minus_module == 43508520ull);
    CHECK(!rec.module_is_slab);
    CHECK(near_rel(rec.livemem_module_gib, 759316480.0 / 1073741824.0, 1e-12) && rec.livemem_module_gib > 0.707 && rec.livemem_module_gib < 0.708);
    CHECK(near_rel(rec.slab_500k_gib, 802825000.0 / 1073741824.0, 1e-12) && rec.slab_500k_gib > 0.747 && rec.slab_500k_gib < 0.748);
    CHECK(near_rel(rec.slab_2m_gib, 2.9908, 1e-4));
    CHECK(br::kLiveMemHbm2Bytes == br::kModLiveMemMiniBytes + br::kModLiveMemVaultExtBytes);   // module == Mini + VaultExt
    CHECK(br::kLiveMemHbm2Bytes != r5::kBytesAt500k);                                           // the two numbers are NOT the same budget
    // Brain-v1 E1 coproc set is unchanged and the slab budget uses the larger repo_kv_slab_v1 figure.
    CHECK(br::kElasticE1CoprocBytes == 4203530010ull && r5::kBudgetE1BrainBytes == 4203699241ull);
    CHECK(r5::kBudgetE1BrainBytes - br::kElasticE1CoprocBytes == 169231ull);
    // Late-mount quad alignment: 2M is not quad aligned; the aligned capacity (2,000,896) costs 1,438,656 B
    // (896 x 1,605.65 B, 64 B aligned) more and still fits.
    const uint64_t tq = r5::align_quad_tokens(r5::kTokens2m);
    CHECK(tq == 2000896u && r5::bytes_5l_cacheline(tq) - p5.slab_alloc_bytes == 1438656u);
    CHECK(r5::plan_hbm2_contract_5l_shared(tq).fits_alloc);
}

// ---------------------------------------------------------------------------
// 7. B=4 zero-copy shared slab reference counting + registry budget gate
// ---------------------------------------------------------------------------
void test_shared_slab_refcount() {
    r5::SharedSlabRegistry reg;
    r5::MountRequest r{};
    r.repo_tokens = r5::kTokens2m; r.bos_stripped = true; r.layer_mask = r5::kLayerMask5L;
    r.warm = false; r.repo_map_tokens = 1024u; r.fingerprint = 0x5L;
    const r5::MountResult m = reg.mount(r);
    CHECK(m.status == r5::MountStatus::Ok && m.slab_id >= 0 && !m.reused_shared);
    const int32_t id = m.slab_id;
    const uint64_t slab_bytes = r5::bytes_5l_cacheline(r5::kTokens2m);
    CHECK(reg.shared_bytes_in_use() == slab_bytes && reg.live_slabs() == 1u && reg.refcount(id) == 0u);
    // 4 batch slots acquire the SAME slab: bytes are counted once (zero-copy), refcount reaches 4.
    for (uint32_t s = 0u; s < 4u; ++s) CHECK(reg.acquire(id, s));
    CHECK(reg.refcount(id) == 4u && reg.total_refs() == 4u);
    CHECK(reg.shared_bytes_in_use() == slab_bytes);
    CHECK(reg.overlay_bytes_in_use() == 4u * 512u);
    for (uint32_t s = 0u; s < 4u; ++s) CHECK(reg.slot_holds(id, s));
    CHECK(!reg.acquire(id, 0u));                                 // one reference per slot
    CHECK(!reg.acquire(id, 4u) && !reg.acquire(7, 0u) && !reg.acquire(-1, 0u));
    // Re-mount with the same fingerprint reuses the shared slab (zero-copy hit), no extra bytes.
    r.warm = true;
    const r5::MountResult m2 = reg.mount(r);
    CHECK(m2.status == r5::MountStatus::Ok && m2.slab_id == id && m2.reused_shared);
    CHECK(reg.shared_bytes_in_use() == slab_bytes && reg.live_slabs() == 1u);
    r.repo_tokens = 500000u;
    CHECK(reg.mount(r).status == r5::MountStatus::RejectStaleFingerprint);   // same fp, different geometry
    r.repo_tokens = r5::kTokens2m;
    // Release: freed only when the last reference drops.
    CHECK(!reg.release(id, 0u) && reg.refcount(id) == 3u);
    CHECK(!reg.release(id, 1u) && !reg.release(id, 2u) && reg.refcount(id) == 1u);
    CHECK(!reg.release(id, 1u) && !reg.release(9u, 0u) && !reg.release(id, 4u));
    CHECK(reg.release(id, 3u));                                  // last ref => slab freed
    CHECK(reg.live_slabs() == 0u && reg.shared_bytes_in_use() == 0u && reg.refcount(id) == 0u);
    CHECK(reg.slab(id) != nullptr && !reg.slab(id)->live);
    CHECK(!reg.acquire(id, 0u));
    CHECK(std::strcmp(reg.tombstone(id, 0u, 8u).reject, "no_such_slab") == 0);
    // release_slot_all
    CHECK(reg.mount(r).slab_id == id);
    for (uint32_t s = 0u; s < 4u; ++s) reg.acquire(id, s);
    CHECK(reg.release_slot_all(0u) == 1u && reg.refcount(id) == 3u);
    CHECK(reg.release_slot_all(0u) == 0u);

    // KILL-3 via the registry: B=4 private 2M replicas (4 distinct fingerprints) do NOT fit the budget,
    // while one shared slab does. Mounting is refused with RejectBudgetOom and allocates nothing.
    r5::SharedSlabRegistry reg2;
    uint32_t mounted = 0u;
    for (uint64_t f = 1u; f <= 4u; ++f) {
        r.fingerprint = f; r.warm = false; r.repo_map_tokens = 1024u;
        const r5::MountResult mm = reg2.mount(r, r5::bytes_5l_cacheline(16384u) * 4u);
        if (mm.status == r5::MountStatus::Ok) ++mounted;
        else CHECK(mm.status == r5::MountStatus::RejectBudgetOom && mm.slab_id < 0);
    }
    CHECK(mounted == 3u);                                         // 3 x 3.21 GiB + tails fit, the 4th replica does not
    CHECK(reg2.live_slabs() == 3u && reg2.shared_bytes_in_use() == 3u * slab_bytes);
    // A tiny budget refuses even one slab (fail-closed, nothing allocated).
    r5::SharedSlabRegistry tiny(1u << 20);
    r.fingerprint = 1u;
    CHECK(tiny.mount(r).status == r5::MountStatus::RejectBudgetOom && tiny.shared_bytes_in_use() == 0u);
    // Registry full (8 slabs) => RejectRegistryFull.
    r5::SharedSlabRegistry reg8;
    uint32_t ok_mounts = 0u;
    r5::MountStatus last = r5::MountStatus::Ok;
    for (uint64_t f = 1u; f <= 9u; ++f) {
        r.fingerprint = f; r.repo_tokens = 1024u; r.repo_map_tokens = 1024u;
        const r5::MountResult mm = reg8.mount(r);
        last = mm.status;
        ok_mounts += (mm.status == r5::MountStatus::Ok) ? 1u : 0u;
    }
    CHECK(ok_mounts == 8u && last == r5::MountStatus::RejectRegistryFull);
    CHECK(reg8.live_slabs() == 8u);
    // Cards: 1,954 for 500K (last card short), 7,813 for 2M.
    const auto cards500 = r5::SharedSlabRegistry::build_cards(500000u, 256u);
    CHECK(cards500.size() == 1954u && cards500.back().tok_offset == 1953u * 256u && cards500.back().tok_len == 32u);
    CHECK(r5::SharedSlabRegistry::build_cards(0u, 256u).empty() && r5::SharedSlabRegistry::build_cards(10u, 0u).empty());
}

// ---------------------------------------------------------------------------
// 8. HTTP control-plane bridge
// ---------------------------------------------------------------------------
h5::HttpResponse dispatch(h5::RepoKvSlab5lHttpBridge& b, const char* method, const char* path, const char* body = "") {
    const h5::HttpRequest rq{method, path, body};
    const auto r = b.route_dispatch(rq);
    if (!r) { h5::HttpResponse nf{}; nf.status = -1; return nf; }
    return *r;
}

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

void test_http_bridge() {
    h5::RepoKvSlab5lHttpBridge b;
    // Disabled: strict no-op on known routes (even for garbage bodies), nullopt on unknown paths.
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount", "not json at all {{{");
        CHECK(r.status == 200 && contains(r.body, "\"enabled\":false") && !contains(r.body, "slabs"));
        const auto s = dispatch(b, "GET", "/api/repo_kv_slab_5l/status");
        CHECK(s.status == 200 && s.body == r.body);               // deterministic identical body
        const auto u = dispatch(b, "GET", "/api/repo_kv_slab_5l/unknown");
        CHECK(u.status == -1);
        CHECK(b.route_dispatch(h5::HttpRequest{"GET", "/api/other", ""}) == std::nullopt);
        CHECK(b.route_dispatch(h5::HttpRequest{"GET", "/api/repo_kv_slab_5l/status/x", ""}) == std::nullopt);
    }
    // Wrong method => 405 (enabled).
    b.configure(true, 2000000u);
    CHECK(b.enabled());
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/status").status == 405);
    CHECK(dispatch(b, "GET", "/api/repo_kv_slab_5l/mount").status == 405);
    CHECK(dispatch(b, "PUT", "/api/repo_kv_slab_5l/compact").status == 405);
    // Status before any mount.
    {
        const auto s = dispatch(b, "GET", "/api/repo_kv_slab_5l/status");
        CHECK(s.status == 200 && contains(s.body, "\"enabled\":true") && contains(s.body, "\"live_slabs\":0"));
        CHECK(contains(s.body, "\"slab_bytes_500k\":802825000") && contains(s.body, "\"slab_bytes_2m\":3211300000"));
        CHECK(contains(s.body, "\"livemem_module_bytes\":759316480") && contains(s.body, "\"plan_fits\":true"));
        CHECK(contains(s.body, "\"layer_mask\":248") && contains(s.body, "\"mode\":\"5L_late_warmup\""));
    }
    // KILL-1: unstripped BOS (explicit false / absent) => 400, nothing mounted.
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                   R"({"repo_tokens":500000,"bos_stripped":false,"warm":false,"repo_map_tokens":4096,"fingerprint":11})").status == 400);
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":false,"warm":false,"repo_map_tokens":4096,"fingerprint":11})");
        CHECK(r.status == 400 && contains(r.body, "\"error\":\"cold_unstripped_bos\"") && contains(r.body, "\"kill\":\"KILL-1\""));
    }
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount", R"({"repo_tokens":500000,"fingerprint":11})");
        CHECK(r.status == 400 && contains(r.body, "unstripped_bos") && contains(r.body, "KILL-1"));
    }
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":false,"warm":true,"fingerprint":11})");
        CHECK(r.status == 400 && contains(r.body, "\"error\":\"unstripped_bos\""));
    }
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/mount", R"({"repo_tokens":500000,"bos_stripped":true})").status == 400);  // no fingerprint
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":true,"warm":false,"repo_map_tokens":10,"fingerprint":11})");
        CHECK(r.status == 400 && contains(r.body, "reject_too_early"));
    }
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":true,"layer_mask":257,"warm":true,"fingerprint":11})");
        CHECK(r.status == 400 && contains(r.body, "reject_bad_layer_mask"));
    }
    // Valid cold mount (BOS stripped, 5L mask, repo map ready).
    int64_t slab_id = -1;
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":true,"layer_mask":248,"warm":false,"repo_map_tokens":4096,"fingerprint":11})");
        CHECK(r.status == 200 && contains(r.body, "\"status\":\"mounted\"") && contains(r.body, "\"reused_shared\":false"));
        CHECK(contains(r.body, "\"slab_bytes\":802825024") && contains(r.body, "\"cards\":1954") && contains(r.body, "\"fits_pro7_arena\":true"));
        slab_id = std::stoll(r.body.substr(r.body.find("\"slab_id\":") + 10u));
        CHECK(slab_id >= 0);
    }
    // Same fingerprint => zero-copy reuse.
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":true,"warm":true,"fingerprint":11})");
        CHECK(r.status == 200 && contains(r.body, "\"reused_shared\":true") && contains(r.body, "\"zero_copy\":true"));
    }
    // Acquire by 4 slots, release, tombstone, compact.
    for (int s = 0; s < 4; ++s) {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/acquire",
                                std::string(R"({"slab_id":)" + std::to_string(slab_id) + ",\"slot\":" + std::to_string(s) + "}").c_str());
        CHECK(r.status == 200 && contains(r.body, "\"acquired\":true"));
    }
    CHECK(contains(dispatch(b, "GET", "/api/repo_kv_slab_5l/status").body, "\"refcount\":4"));
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/acquire", R"({"slab_id":42,"slot":0})").status == 404);
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/acquire", R"({"slab_id":0,"slot":9})").status == 400);
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/acquire", R"({"slot":0})").status == 400);
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + R"(,"start_tok":256,"end_tok":512})");
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/tombstone", body.c_str());
        CHECK(r.status == 200 && contains(r.body, "\"ok\":true") && contains(r.body, "\"spans\":1") && contains(r.body, "\"compacted\":false"));
    }
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + R"(,"start_tok":300,"end_tok":600})");
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/tombstone", body.c_str());
        CHECK(r.status == 200 && contains(r.body, "\"merged\":true") && contains(r.body, "\"dead_tokens\":344"));
    }
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + R"(,"start_tok":600,"end_tok":300})");
        CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/tombstone", body.c_str()).status == 400);
    }
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/tombstone", R"({"slab_id":42,"start_tok":0,"end_tok":8})").status == 404);
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + "}");
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/compact", body.c_str());
        CHECK(r.status == 200 && contains(r.body, "\"triggered\":true") && contains(r.body, "\"tokens_before\":500000") &&
              contains(r.body, "\"tokens_after\":499656") && contains(r.body, "\"freed_bytes\":552344"));
    }
    {
        const auto s = dispatch(b, "GET", "/api/repo_kv_slab_5l/status");
        CHECK(contains(s.body, "\"tombstones\":2") && contains(s.body, "\"compactions\":1") && contains(s.body, "\"rebase_epoch\":1"));
        CHECK(contains(s.body, "\"mounts\":2") && contains(s.body, "\"slab_id\":"));
    }
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + ",\"slot\":1})");
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/release", body.c_str());
        CHECK(r.status == 200 && contains(r.body, "\"freed\":false") && contains(r.body, "\"refcount\":3"));
    }
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/release", R"({"slab_id":42,"slot":1})").status == 404);
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/release", R"({"slot":1})").status == 400);
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + ",\"slot\":1})");
        CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/release", body.c_str()).status == 400);   // slot not held
    }
    {
        const auto body = std::string(R"({"slab_id":)" + std::to_string(slab_id) + R"(,"all_slots":true})");
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/release", body.c_str());
        CHECK(r.status == 200 && contains(r.body, "\"freed\":true"));
    }
    CHECK(contains(dispatch(b, "GET", "/api/repo_kv_slab_5l/status").body, "\"live_slabs\":0"));
    CHECK(dispatch(b, "POST", "/api/repo_kv_slab_5l/compact", R"({"slab_id":0})").status == 404);  // slab 0 was freed
    // KILL-3 via HTTP: a budget-starved bridge answers 409 on a valid mount.
    b.configure(true, 500000u, 1u << 20);
    {
        const auto r = dispatch(b, "POST", "/api/repo_kv_slab_5l/mount",
                                R"({"repo_tokens":500000,"bos_stripped":true,"warm":false,"repo_map_tokens":4096,"fingerprint":3})");
        CHECK(r.status == 409 && contains(r.body, "\"error\":\"hbm2_budget_oom\"") && contains(r.body, "\"kill\":\"KILL-3\""));
        CHECK(contains(dispatch(b, "GET", "/api/repo_kv_slab_5l/status").body, "\"budget_rejects\":1"));
    }
    CHECK(h5::http_status_text(405) == "Method Not Allowed" && h5::http_status_text(409) == "Conflict");
    {
        uint64_t v = 0u;
        CHECK(h5::json_u64(R"({"a": 42, "b":"x"})", "a", v) && v == 42u);
        CHECK(!h5::json_u64(R"({"a": 42})", "missing", v));
        CHECK(!h5::json_u64(R"({"a": "str"})", "a", v));
        bool bv = false;
        CHECK(h5::json_bool(R"({"x": true})", "x", bv) && bv);
        CHECK(!h5::json_bool(R"({"x": 1})", "x", bv));
        CHECK(!h5::json_bool(R"({"x": null})", "x", bv));
    }
}

// ---------------------------------------------------------------------------
// 9. Sidecar control-plane opt-in
// ---------------------------------------------------------------------------
void test_sidecar_ctl() {
    const r5::SidecarCtl off = r5::resolve_sidecar_ctl(false, 0u);
    CHECK(!off.requested && !off.advertise && off.decision == std::string("off"));
    char line[320];
    CHECK(r5::format_sidecar_log_line(off, line, sizeof(line)) == 0);   // OFF => zero stdout bytes (bit-identical)
    const r5::SidecarCtl on2m = r5::resolve_sidecar_ctl(true, 0u);
    CHECK(on2m.requested && on2m.advertise && on2m.decision == std::string("on") && on2m.repo_tokens == 2000000u);
    CHECK(on2m.plan.fits_alloc && on2m.plan.slab_alloc_bytes == 3211300032ull);
    const r5::SidecarCtl on500k = r5::resolve_sidecar_ctl(true, 500000u);
    CHECK(on500k.advertise && on500k.repo_tokens == 500000u && on500k.plan.slab_alloc_bytes == 802825024ull);
    CHECK(r5::format_sidecar_log_line(on500k, line, sizeof(line)) > 0 && contains(line, "repo_kv_slab_5l: ON") &&
          contains(line, "repo_tokens=500000") && contains(line, "decision=on"));
    // Absurd token counts fail closed and advertise nothing.
    const r5::SidecarCtl huge = r5::resolve_sidecar_ctl(true, r5::kMaxRepoTokens + 1u);
    CHECK(huge.requested && !huge.advertise && huge.decision == std::string("hbm2_budget_oom"));
    const r5::SidecarCtl maxok = r5::resolve_sidecar_ctl(true, r5::kMaxRepoTokens);
    CHECK(maxok.requested && maxok.advertise == maxok.plan.fits_alloc);   // 6.2M tokens: 9.95 GiB slab + E1 => still fits
    CHECK(r5::format_sidecar_log_line(huge, line, sizeof(line)) > 0 && contains(line, "repo_kv_slab_5l: OFF"));
    // Env truth set matches pro7_sidecar_main.cpp's env_flag_on.
    CHECK(r5::slab5l_env_enabled("1") && r5::slab5l_env_enabled("true") && r5::slab5l_env_enabled("T") && r5::slab5l_env_enabled("yes"));
    CHECK(!r5::slab5l_env_enabled("0") && !r5::slab5l_env_enabled("") && !r5::slab5l_env_enabled("false") && !r5::slab5l_env_enabled(nullptr));
    CHECK(!r5::slab5l_env_enabled("off") && !r5::slab5l_env_enabled("no"));
    // The opt-in implies the LiveMem capability bit only when advertised (Op 17..18 ride on it).
    const uint32_t caps_off = 0u;
    const uint32_t caps_on = caps_off | (on2m.advertise ? ps::kPro7CapLiveMem : 0u);
    CHECK(caps_off == 0u && (caps_on & ps::kPro7CapLiveMem) != 0u);
}

} // namespace

int main() {
    test_abi_wire_zero_break();
    test_5l_mask();
    test_unstripped_bos_hard_reject();
    test_tombstone_basic_and_merge();
    test_tombstone_compaction_and_forced_full();
    test_120_edit_day_simulation();
    test_online_lse_parity();
    test_hbm2_budget_reconciliation();
    test_shared_slab_refcount();
    test_http_bridge();
    test_sidecar_ctl();
    std::printf("test_w116_b_repo_kv_slab_5l_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
