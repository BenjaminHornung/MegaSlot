// CPU-only tests for nemochonk_pro7_dual_gpu_plan.hpp (no GPU, no network, no engine linkage).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include -pthread nefon/tests/test_pro7_dual_gpu_plan_cpu.cpp
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include -pthread nefon/tests/test_pro7_dual_gpu_plan_cpu.cpp

#include "nemochonk_pro7_dual_gpu_plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace hf::nemochonk::pro7;

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(c)) {                                                           \
            ++g_fail;                                                         \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);          \
        }                                                                     \
    } while (0)

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// 1. Arena profiles
// ---------------------------------------------------------------------------

static uint64_t item_mib(const Pro7ArenaPlan& p, std::string_view needle) {
    for (const ArenaItem& it : p.items()) {
        if (it.name.find(needle) != std::string_view::npos) return round_mib(it.bytes);
    }
    return 0;
}

static void test_profiles() {
    std::printf("[1] static 15,872 MiB arena profiles\n");
    CHECK(kArenaBytes == 15872ull * 1048576ull && kArenaBytes == 16642998272ull);
    CHECK(kDsaBytesPerToken == 2592);
    CHECK(4 * kTokensPerM * kDsaBytesPerToken == 10368ull * kMiB);  // exactly 10,368 MiB at 4M

    // Profile 1: 4M + HybTree + workspace = 11,047 MiB.
    const auto p1 = Pro7ArenaPlan::profile1();
    const auto v1 = p1.validate();
    CHECK(v1.ok && v1.reason == ArenaReject::None);
    CHECK(round_mib(v1.total_bytes) == 11047);
    CHECK(v1.total_bytes == 4 * kTokensPerM * 2592 + kHybTreeBytes + 512 * kMiB);
    CHECK(round_mib(v1.free_bytes) == 4825);
    CHECK(v1.aligned_bytes >= v1.total_bytes && v1.aligned_bytes - v1.total_bytes < 3 * kOffsetAlign);
    CHECK(item_mib(p1, "DSA") == 10368 && item_mib(p1, "HybTree") == 167 && item_mib(p1, "workspace") == 512);

    // Profile 1C: 3.5M + Role C = 15,342 MiB, 530 MiB free.
    const auto p1c = Pro7ArenaPlan::profile1c();
    const auto v1c = p1c.validate();
    CHECK(v1c.ok);
    CHECK(round_mib(v1c.total_bytes) == 15342);
    CHECK(round_mib(v1c.free_bytes) == 530);
    CHECK(item_mib(p1c, "DSA") == 9072 && item_mib(p1c, "Role C") == 5591);
    CHECK(p1c.ctx_tokens() == 3670016);

    // 4M + Role C = 16,638 MiB > 15,872 MiB: fail closed, over by 766 MiB.
    const auto bad = Pro7ArenaPlan::profile1_requested_with_role_c();
    const auto vb  = bad.validate();
    CHECK(!vb.ok && vb.reason == ArenaReject::OverArena);
    CHECK(round_mib(vb.total_bytes) == 16638);
    CHECK(round_mib(vb.over_bytes) == 766);
    CHECK(vb.free_bytes == 0);
    CHECK(bad.layout().empty());  // no offset table is ever produced for a failing plan
    CHECK(!Pro7ArenaPlan::profile1c(4 * kTokensPerM).validate().ok);

    // Profile 2: encoders + 2M + HybTree = 13,358 MiB, 2,514 MiB free.
    const auto p2 = Pro7ArenaPlan::profile2();
    const auto v2 = p2.validate();
    CHECK(v2.ok);
    CHECK(round_mib(v2.total_bytes) == 13358);
    CHECK(round_mib(v2.free_bytes) == 2514);
    CHECK(item_mib(p2, "DSA") == 5184 && item_mib(p2, "Cohere") == 2050 && item_mib(p2, "Pixtral") == 1560);
    CHECK(item_mib(p2, "V-JEPA 2.1") == 572 && item_mib(p2, "V-JEPA 2.0") == 614 && item_mib(p2, "EAT") == 589 &&
          item_mib(p2, "OpticPak") == 572 && item_mib(p2, "activations") == 2048);
    CHECK(kPixtralInt8 == 1635778560ull);

    // Longest context with Role C: 3.70M tokens, exact boundary.
    const uint64_t tmax = Pro7ArenaPlan::max_context_tokens(ProfileKind::Profile1C);
    std::printf("    longest Role C context: %llu tokens = %.3fM\n", static_cast<unsigned long long>(tmax),
                static_cast<double>(tmax) / static_cast<double>(kTokensPerM));
    CHECK(static_cast<double>(tmax) / static_cast<double>(kTokensPerM) > 3.69 &&
          static_cast<double>(tmax) / static_cast<double>(kTokensPerM) < 3.71);
    CHECK(Pro7ArenaPlan::profile1c(tmax).validate().ok);
    CHECK(!Pro7ArenaPlan::profile1c(tmax + 1).validate().ok);
    const uint64_t t1max = Pro7ArenaPlan::max_context_tokens(ProfileKind::Profile1);
    CHECK(Pro7ArenaPlan::profile1(t1max).validate().ok && !Pro7ArenaPlan::profile1(t1max + 1).validate().ok);
    CHECK(t1max > 4 * kTokensPerM);

    // Offset tables: ordered, 256 B aligned, disjoint, inside the arena; switching is deterministic.
    for (const Pro7ArenaPlan& p : {p1, p1c, p2}) {
        const auto lay = p.layout();
        CHECK(lay.size() == p.items().size());
        uint64_t end = 0;
        bool good = true;
        for (const ArenaSlot& s : lay) {
            if (s.offset % kOffsetAlign != 0 || s.offset < end) good = false;
            end = s.offset + s.bytes;
        }
        CHECK(good && end <= kArenaBytes);
    }
    {
        const auto first = p1.layout();
        bool stable = true;
        for (int i = 0; i < 50; ++i) {  // Profile 1 <-> 2 fifty times: same arena base, same tables, no growth
            const auto l2 = p2.layout();
            const auto l1 = Pro7ArenaPlan::profile1().layout();
            if (l2.empty() || l2[0].offset != 0 || l1.size() != first.size()) stable = false;
            for (size_t k = 0; k < first.size(); ++k) {
                if (l1[k].offset != first[k].offset || l1[k].bytes != first[k].bytes) stable = false;
            }
        }
        CHECK(stable);
    }
}

static void test_arena_mutations() {
    std::printf("[1b] fail-closed arena mutations\n");
    {   // mislabeled: Role C smuggled into Profile 1
        auto p = Pro7ArenaPlan::profile1();
        p.add_item_for_test({"Role C", kRoleCBytes, ItemClass::RoleC});
        CHECK(p.validate().reason == ArenaReject::KindMismatch);
    }
    {   // Profile 1C without Role C
        auto p = Pro7ArenaPlan::profile1c();
        auto& it = p.mutable_items_for_test();
        it.erase(std::remove_if(it.begin(), it.end(), [](const ArenaItem& x) { return x.cls == ItemClass::RoleC; }), it.end());
        CHECK(p.validate().reason == ArenaReject::KindMismatch);
    }
    {   // Profile 2 without encoders / with Role C
        auto p = Pro7ArenaPlan::profile2();
        auto& it = p.mutable_items_for_test();
        it.erase(std::remove_if(it.begin(), it.end(), [](const ArenaItem& x) { return x.cls == ItemClass::Encoder; }), it.end());
        CHECK(p.validate().reason == ArenaReject::KindMismatch);
        auto q = Pro7ArenaPlan::profile2();
        q.add_item_for_test({"Role C", kRoleCBytes, ItemClass::RoleC});
        CHECK(q.validate().reason == ArenaReject::KindMismatch);
    }
    {   // zero-size item, duplicate name, byte overflow
        auto p = Pro7ArenaPlan::profile1();
        p.mutable_items_for_test()[1].bytes = 0;
        CHECK(p.validate().reason == ArenaReject::ZeroItem);
        auto d = Pro7ArenaPlan::profile1();
        d.mutable_items_for_test()[1].name = d.items()[0].name;
        CHECK(d.validate().reason == ArenaReject::DuplicateItem);
        auto o = Pro7ArenaPlan::profile1();
        o.mutable_items_for_test()[0].bytes = UINT64_MAX - 10;
        CHECK(o.validate().reason == ArenaReject::Overflow);
    }
    {   // absurd / zero context
        CHECK(Pro7ArenaPlan::profile1(0).validate().reason == ArenaReject::BadContext);
        CHECK(Pro7ArenaPlan::profile1(uint64_t{1} << 62).validate().reason == ArenaReject::BadContext);
        CHECK(Pro7ArenaPlan::profile2(0).validate().reason == ArenaReject::BadContext);
        CHECK(Pro7ArenaPlan::profile1c(0).validate().reason == ArenaReject::BadContext);
    }
    {   // a smaller arena rejects what the real one accepts; exactly-fitting arena accepts
        const auto p = Pro7ArenaPlan::profile1();
        const auto v = p.validate();
        CHECK(!p.validate(v.aligned_bytes - 1).ok);
        CHECK(p.validate(v.aligned_bytes).ok && p.validate(v.aligned_bytes).free_bytes == 0);
        CHECK(Pro7ArenaPlan::profile1().validate(10 * kMiB).reason == ArenaReject::OverArena);
        CHECK(Pro7ArenaPlan::max_context_tokens(ProfileKind::Profile1, 100 * kMiB) == 0);
    }
    {   // empty plan
        auto p = Pro7ArenaPlan::profile1();
        p.mutable_items_for_test().clear();
        CHECK(p.validate().reason == ArenaReject::Empty);
    }
}

// ---------------------------------------------------------------------------
// 2. PCIe policy + Q/O link model
// ---------------------------------------------------------------------------

static void test_pcie() {
    std::printf("[2] PCIe lane policy + Q/O link model\n");
    const PcieLink x16{16, 16}, x8{8, 16}, x4{4, 16}, x4g3{4, 8}, x16g3{16, 8};
    CHECK(PcieLanePolicy::validate(x16, x4).ok);
    CHECK(PcieLanePolicy::validate(x8, x8).reason == PcieReject::XtxNotX16);   // x8/x8 board
    CHECK(PcieLanePolicy::validate(x8, x4).reason == PcieReject::XtxNotX16);
    CHECK(PcieLanePolicy::validate(x4, x16).reason == PcieReject::LanesSwapped);
    CHECK(PcieLanePolicy::validate(x16, x8).reason == PcieReject::Pro7NotX4);   // strict by default
    CHECK(PcieLanePolicy::validate(x16, x8, true).ok);                          // opt-in wider slot
    CHECK(PcieLanePolicy::validate(x16, PcieLink{2, 16}, true).reason == PcieReject::Pro7NotX4);  // x2 is never ok
    CHECK(PcieLanePolicy::validate(x16, x4g3).reason == PcieReject::Pro7Downtrained);  // Gen3 / Gen1 downtrain
    CHECK(PcieLanePolicy::validate(x16g3, x4).reason == PcieReject::XtxDowntrained);
    CHECK(PcieLanePolicy::validate(PcieLink{}, PcieLink{}).reason == PcieReject::XtxNotX16);

    CHECK(Pro7QoModel::q_bytes() == 32768);
    CHECK(Pro7QoModel::qo_bytes_per_layer_step() == 65536);  // "65.5 KB" per layer and step
    CHECK(Pro7QoModel::qo_bytes_per_step() == 524288);
    const double ov = Pro7QoModel::x4_vs_x8_overhead();
    std::printf("    x4 vs x8 step overhead (whole attention on the Pro VII, 4M): %+.2f %%\n", ov * 100.0);
    CHECK(ov > 0.005 && ov < 0.007);
    CHECK(Pro7QoModel::whole_attention_extra_ms(kChipsetX4) > Pro7QoModel::whole_attention_extra_ms(kCpuX8));
    // The rejected design (ship KV to the XTX) costs 2.03 ms on x4 / 0.97 ms on x8 per step.
    const double ship4 = Pro7QoModel::kv_ship_extra_ms(kChipsetX4), ship8 = Pro7QoModel::kv_ship_extra_ms(kCpuX8);
    CHECK(ship4 > 2.02 && ship4 < 2.04 && ship8 > 0.96 && ship8 < 0.98);
    CHECK(Pro7QoModel::whole_attention_extra_ms(kChipsetX4) < ship4);  // queries beat shipping KV (0.87 < 2.03 ms)
    // Pure transfer of Q+O per step on x4 is far below a millisecond.
    CHECK(static_cast<double>(Pro7QoModel::qo_bytes_per_step()) / kChipsetX4.bytes_per_s * 1e3 < 0.1);
}

// ---------------------------------------------------------------------------
// 3. Preflight
// ---------------------------------------------------------------------------

static Pro7PreflightInput golden() {
    Pro7PreflightInput in;
    in.amd_agents = {"gfx1100", "gfx906:sramecc+:xnack-"};
    in.env = {{"HSA_USERPTR_FOR_PAGED_MEM", "0"}, {"HSA_SVM_FOR_PAGED_MEM", "0"}};
    in.kernel_cmdline =
        "quiet splash pci=realloc pcie_aspm=off iommu=pt amd_iommu=on amdgpu.noretry=0 "
        "amdgpu.vm_fragment_size=9 ttm.pages_limit=4325376";
    in.os_id = "ubuntu";
    return in;
}

template <class Fn>
static PreflightResult with(Fn&& fn) {
    Pro7PreflightInput in = golden();
    fn(in);
    return Pro7PreflightCheck::run(in);
}

static void test_preflight() {
    std::printf("[3] Linux Day-1 preflight / Pop!_OS guard\n");
    {
        const auto r = Pro7PreflightCheck::run(golden());
        CHECK(r.ok() && r.findings.empty());
    }
    // gfx1036 iGPU / 3 agents (ROCm#2936)
    {
        const auto r = with([](Pro7PreflightInput& in) { in.amd_agents.push_back("gfx1036"); });
        CHECK(!r.ok() && r.has("AMD_AGENT_COUNT") && r.has("IGPU_GFX1036"));
        const auto r2 = with([](Pro7PreflightInput& in) { in.amd_agents = {"gfx906:sramecc+:xnack-", "gfx1036"}; });
        CHECK(!r2.ok() && r2.has("IGPU_GFX1036") && r2.has("NO_GFX1100") && !r2.has("AMD_AGENT_COUNT"));
        CHECK(with([](Pro7PreflightInput& in) { in.amd_agents = {"gfx1100"}; }).has("NO_GFX906"));
        CHECK(with([](Pro7PreflightInput& in) { in.amd_agents.clear(); }).errors() >= 2);
    }
    // ECC
    CHECK(with([](Pro7PreflightInput& in) { in.amd_agents[1] = "gfx906:sramecc-:xnack-"; }).has("ECC_OFF"));
    CHECK(with([](Pro7PreflightInput& in) { in.amd_agents[1] = "gfx906"; }).has("ECC_OFF"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " amdgpu.ras_enable=0"; }).has("RAS_DISABLED"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " amdgpu.ras_enable=0 amdgpu.ras_enable=1"; }).ok());
    // environment
    CHECK(with([](Pro7PreflightInput& in) { in.env.emplace_back("HSA_OVERRIDE_GFX_VERSION", "11.0.0"); }).has("HSA_OVERRIDE_SET"));
    CHECK(with([](Pro7PreflightInput& in) { in.env.emplace_back("HSA_OVERRIDE_GFX_VERSION", ""); }).has("HSA_OVERRIDE_SET"));
    CHECK(with([](Pro7PreflightInput& in) { in.env.erase(in.env.begin()); }).has("HSA_USERPTR"));
    CHECK(with([](Pro7PreflightInput& in) { in.env[0].second = "1"; }).has("HSA_USERPTR"));
    CHECK(with([](Pro7PreflightInput& in) { in.env.pop_back(); }).has("HSA_SVM"));
    CHECK(with([](Pro7PreflightInput& in) { in.env[1].second = "1"; }).has("HSA_SVM"));
    // kernel command line
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline = "quiet ttm.pages_limit=4325376"; }).has("VM_FRAGMENT_SIZE"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " amdgpu.vm_fragment_size=8"; }).has("VM_FRAGMENT_SIZE"));  // last wins
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " amdgpu.vm_fragment_size=8 amdgpu.vm_fragment_size=9"; }).ok());
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline = "amdgpu.vm_fragment_size=99"; }).has("VM_FRAGMENT_SIZE"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline = "amdgpu.vm_fragment_size=9"; }).has("TTM_PAGES_LIMIT"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " ttm.pages_limit=abc"; }).has("TTM_PAGES_LIMIT"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " ttm.pages_limit=-1"; }).has("TTM_PAGES_LIMIT"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " ttm.pages_limit="; }).has("TTM_PAGES_LIMIT"));
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " ttm.pages_limit=9223372036854775807"; }).ok());  // huge (no overflow) is fine
    CHECK(with([](Pro7PreflightInput& in) { in.kernel_cmdline += " ttm.pages_limit=999999999999999999999"; }).has("TTM_PAGES_LIMIT"));  // unparsable
    {
        // boundary: arena + 1 GiB headroom = exactly 4,325,376 pages of 4 KiB
        CHECK((kArenaBytes + kPinnedHeadroomBytes) / kTtmPageBytes == 4325376);
        auto at = [](uint64_t pages) {
            return with([pages](Pro7PreflightInput& in) {
                in.kernel_cmdline = "amdgpu.vm_fragment_size=9 pcie_aspm=off iommu=pt ttm.pages_limit=" + std::to_string(pages);
            });
        };
        CHECK(at(4325376).ok());
        CHECK(at(4325375).has("TTM_PAGES_LIMIT"));
        CHECK(at(kArenaBytes / kTtmPageBytes).has("TTM_PAGES_LIMIT"));  // exactly the arena is not "above" it
    }
    // warnings do not fail the preflight
    {
        const auto r = with([](Pro7PreflightInput& in) { in.kernel_cmdline = "amdgpu.vm_fragment_size=9 ttm.pages_limit=5000000"; });
        CHECK(r.ok() && r.has("PCIE_ASPM") && r.has("IOMMU_PT") && r.findings.size() == 2);
    }
    // Pop!_OS guard
    CHECK(with([](Pro7PreflightInput& in) { in.os_id = "pop"; in.cmdline_is_live_proc = false; }).has("POP_CMDLINE_NOT_LIVE"));
    CHECK(with([](Pro7PreflightInput& in) { in.os_id = "pop"; in.cmdline_is_live_proc = true; }).ok());
    CHECK(with([](Pro7PreflightInput& in) { in.os_id = "ubuntu"; in.cmdline_is_live_proc = false; }).ok());

    // io_uring: SQPOLL never together with COOP_TASKRUN / DEFER_TASKRUN
    auto ring = [](uint32_t flags) {
        return with([flags](Pro7PreflightInput& in) { in.io_uring_in_use = true; in.io_uring_setup_flags = flags; });
    };
    CHECK(ring(kIoUringSetupSqpoll | kIoUringSetupCoopTaskrun).has("IOURING_SQPOLL_TASKRUN"));
    CHECK(ring(kIoUringSetupSqpoll | kIoUringSetupDeferTaskrun | kIoUringSetupSingleIssuer).has("IOURING_SQPOLL_TASKRUN"));
    CHECK(ring(kIoUringSetupSqpoll | kIoUringSetupCoopTaskrun | kIoUringSetupDeferTaskrun).has("IOURING_SQPOLL_TASKRUN"));
    CHECK(ring(kIoUringSetupDeferTaskrun).has("IOURING_DEFER_NEEDS_SINGLE_ISSUER"));
    CHECK(ring(kIoUringSetupSqpoll).ok());
    CHECK(ring(kIoUringSetupSqpoll | kIoUringSetupSingleIssuer).ok());
    CHECK(ring(kIoUringSetupCoopTaskrun).ok());
    CHECK(ring(kIoUringSetupDeferTaskrun | kIoUringSetupSingleIssuer).ok());
    CHECK(ring(0).ok());
    CHECK(with([](Pro7PreflightInput& in) { in.io_uring_in_use = false; in.io_uring_setup_flags = kIoUringSetupSqpoll | kIoUringSetupCoopTaskrun; }).ok());
    CHECK(!Pro7PreflightCheck::io_uring_flags_valid(kIoUringSetupSqpoll | kIoUringSetupCoopTaskrun));
    CHECK(Pro7PreflightCheck::io_uring_flags_valid(kIoUringSetupSqpoll));

    // Every single trap, applied alone to the golden input, produces >= 1 error (mutation sweep).
    const std::vector<std::pair<const char*, void (*)(Pro7PreflightInput&)>> traps = {
        {"3 agents", [](Pro7PreflightInput& in) { in.amd_agents.push_back("gfx1036"); }},
        {"ECC off", [](Pro7PreflightInput& in) { in.amd_agents[1] = "gfx906:sramecc-:xnack-"; }},
        {"override", [](Pro7PreflightInput& in) { in.env.emplace_back("HSA_OVERRIDE_GFX_VERSION", "9.0.6"); }},
        {"userptr", [](Pro7PreflightInput& in) { in.env[0].second = "1"; }},
        {"svm", [](Pro7PreflightInput& in) { in.env[1].second = "1"; }},
        {"fragment", [](Pro7PreflightInput& in) { in.kernel_cmdline += " amdgpu.vm_fragment_size=4"; }},
        {"ttm", [](Pro7PreflightInput& in) { in.kernel_cmdline += " ttm.pages_limit=1000"; }},
        {"ras", [](Pro7PreflightInput& in) { in.kernel_cmdline += " amdgpu.ras_enable=0"; }},
        {"pop", [](Pro7PreflightInput& in) { in.os_id = "pop"; in.cmdline_is_live_proc = false; }},
        {"uring", [](Pro7PreflightInput& in) { in.io_uring_in_use = true; in.io_uring_setup_flags = kIoUringSetupSqpoll | kIoUringSetupCoopTaskrun; }},
    };
    size_t caught = 0;
    for (const auto& t : traps) {
        Pro7PreflightInput in = golden();
        t.second(in);
        if (!Pro7PreflightCheck::run(in).ok()) ++caught;
        else std::printf("    trap not caught: %s\n", t.first);
    }
    CHECK(caught == traps.size());
}

// ---------------------------------------------------------------------------
// 4. SPSC ring
// ---------------------------------------------------------------------------

static inline void spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}

static DsaQoDescriptor make_desc(uint64_t seq) {
    DsaQoDescriptor d;
    std::memset(&d, 0, sizeof d);
    d.seq            = seq;
    d.payload_offset = (seq % 64) * kDsaQoPayloadBytes;
    d.payload_bytes  = kDsaQoPayloadBytes;
    d.layer          = static_cast<uint32_t>(seq % Pro7QoModel::kDsaLayers);
    d.step           = static_cast<uint32_t>(seq / 8);
    d.kind           = static_cast<uint8_t>(seq & 1);
    d.checksum       = mix64(seq);
    return d;
}
static bool desc_ok(const DsaQoDescriptor& d, uint64_t seq) {
    const DsaQoDescriptor w = make_desc(seq);
    return std::memcmp(&d, &w, sizeof d) == 0;
}

// Deliberately broken ring: no full check (overwrites unread slots).
template <class T, size_t N>
struct BrokenOverwriteRing {
    bool try_push(const T& v) { slots[tail++ & (N - 1)] = v; return true; }
    bool try_pop(T& out) { if (head == tail) return false; out = slots[head++ & (N - 1)]; return true; }
    T slots[N];
    uint64_t head = 0, tail = 0;
};

// FIFO contract: exactly N pushes succeed, the (N+1)-th fails, drain returns 0..N-1 in order, then empty.
template <class Ring, size_t N>
static bool fifo_contract_holds() {
    Ring r;
    size_t accepted = 0;
    for (uint64_t i = 0; i < N + 3; ++i) accepted += r.try_push(make_desc(i)) ? 1u : 0u;
    if (accepted != N) return false;
    for (uint64_t i = 0; i < N; ++i) {
        DsaQoDescriptor d;
        if (!r.try_pop(d) || !desc_ok(d, i)) return false;
    }
    DsaQoDescriptor d;
    return !r.try_pop(d);
}

static void test_ring_single_thread() {
    std::printf("[4a] SPSC ring: layout, wraparound, contract\n");
    using Ring = HostShmSpscRing<DsaQoDescriptor, 8>;
    static_assert(alignof(Ring) == 64 && sizeof(Ring) % 64 == 0);
    CHECK(Ring::head_offset() % 64 == 0 && Ring::tail_offset() % 64 == 0 && Ring::slots_offset() % 64 == 0);
    CHECK(Ring::tail_offset() - Ring::head_offset() >= 64);  // indices on separate cache lines
    CHECK(Ring::slots_offset() - Ring::tail_offset() >= 64);
    CHECK(Ring::required_bytes() == sizeof(Ring) && Ring::kCapacity == 8);

    CHECK((fifo_contract_holds<Ring, 8>()));
    CHECK((fifo_contract_holds<HostShmSpscRing<DsaQoDescriptor, 2>, 2>()));
    CHECK(!(fifo_contract_holds<BrokenOverwriteRing<DsaQoDescriptor, 8>, 8>()));  // mutation MUST fail

    // 100K+ wraparounds with irregular burst sizes.
    Ring r;
    uint64_t pushed = 0, popped = 0;
    uint64_t rng = 12345;
    bool ok = true;
    uint64_t wraps = 0;
    while (popped < 800000) {
        rng = mix64(rng);
        const unsigned burst = 1 + static_cast<unsigned>(rng % 11);
        for (unsigned i = 0; i < burst; ++i) {
            if (!r.try_push(make_desc(pushed))) break;
            ++pushed;
        }
        rng = mix64(rng);
        const unsigned drain = static_cast<unsigned>(rng % 11);
        for (unsigned i = 0; i < drain; ++i) {
            DsaQoDescriptor d;
            if (!r.try_pop(d)) break;
            if (!desc_ok(d, popped)) ok = false;
            ++popped;
            if ((popped & 7) == 0) ++wraps;
        }
        if (pushed - popped > 8 || r.size_approx() != pushed - popped) ok = false;
    }
    while (popped < pushed) {
        DsaQoDescriptor d;
        if (!r.try_pop(d) || !desc_ok(d, popped)) { ok = false; break; }
        ++popped;
    }
    std::printf("    %llu pushes, ~%llu index wraparounds of an 8-slot ring\n", static_cast<unsigned long long>(pushed),
                static_cast<unsigned long long>(wraps));
    CHECK(ok && pushed == popped && wraps >= 100000);

    // In-place construction contract.
    alignas(64) static unsigned char buf[sizeof(Ring) + 64];
    CHECK(Ring::init_in_place(buf, sizeof(Ring)) != nullptr);
    CHECK(Ring::init_in_place(buf + 1, sizeof(Ring)) == nullptr);       // misaligned
    CHECK(Ring::init_in_place(buf, sizeof(Ring) - 1) == nullptr);       // too small
    CHECK(Ring::init_in_place(nullptr, sizeof(Ring)) == nullptr);

    // Descriptor contract (untrusted peer): bounds, alignment, kind, layer.
    const uint64_t slab = 64ull * kDsaQoPayloadBytes;
    DsaQoDescriptor d = make_desc(5);
    CHECK(validate_descriptor(d, slab));
    {
        DsaQoDescriptor m = d; m.payload_offset = slab - kDsaQoPayloadBytes + 64; CHECK(!validate_descriptor(m, slab));
        m = d; m.payload_offset = 63; CHECK(!validate_descriptor(m, slab));
        m = d; m.payload_offset = UINT64_MAX - 31; CHECK(!validate_descriptor(m, slab));
        m = d; m.kind = 2; CHECK(!validate_descriptor(m, slab));
        m = d; m.layer = 8; CHECK(!validate_descriptor(m, slab));
        m = d; m.payload_bytes = kDsaQoPayloadBytes + 64; CHECK(!validate_descriptor(m, slab));
        m = d; m.payload_offset = slab - kDsaQoPayloadBytes; CHECK(validate_descriptor(m, slab));
    }
    OmniEmbedsDescriptor o;
    std::memset(&o, 0, sizeof o);
    o.rows = 256; o.cols = 3072; o.dtype = 0; o.payload_offset = 0;
    CHECK(validate_descriptor(o, 256ull * 3072 * 2));
    CHECK(!validate_descriptor(o, 256ull * 3072 * 2 - 1));
    o.dtype = 2; CHECK(!validate_descriptor(o, 256ull * 3072 * 2));
    o.dtype = 3; CHECK(!validate_descriptor(o, 1ull << 40));
    o.dtype = 0; o.rows = 0; CHECK(!validate_descriptor(o, 1ull << 40));
    o.rows = 0xFFFFFFFFu; o.cols = 0xFFFFFFFFu; CHECK(!validate_descriptor(o, UINT64_MAX));  // overflow guard
    o.rows = 256; o.cols = 3072; o.payload_offset = 100; CHECK(!validate_descriptor(o, 1ull << 40));  // misaligned

    // Region layout: page-aligned, ring + 32 KiB payload slots.
    const ShmQoLayout lay = make_qo_shm_layout<Ring>(64);
    CHECK(lay.ring_offset == 0 && lay.payload_offset % 4096 == 0 && lay.payload_bytes == 64ull * 32768 &&
          lay.total_bytes == lay.payload_offset + lay.payload_bytes && lay.total_bytes % 4096 == 0);
}

template <size_t N>
static bool spsc_threads(uint64_t items) {
    HostShmSpscRing<DsaQoDescriptor, N>* ring = new HostShmSpscRing<DsaQoDescriptor, N>();
    std::atomic<bool> bad{false};
    std::thread cons([&] {
        for (uint64_t i = 0; i < items; ++i) {
            DsaQoDescriptor d;
            while (!ring->try_pop(d)) spin_pause();
            if (!desc_ok(d, i)) { bad.store(true); return; }
        }
    });
    for (uint64_t i = 0; i < items; ++i) {
        const DsaQoDescriptor d = make_desc(i);
        while (!ring->try_push(d)) {
            if (bad.load(std::memory_order_relaxed)) break;
            spin_pause();
        }
        if (bad.load(std::memory_order_relaxed)) break;
    }
    cons.join();
    const bool drained = ring->size_approx() == 0;
    delete ring;
    return !bad.load() && drained;
}

static void test_ring_threads() {
    std::printf("[4b] SPSC ring: multi-threaded correctness + handoff latency\n");
    CHECK(spsc_threads<1024>(3000000));
    CHECK(spsc_threads<64>(2000000));
    CHECK(spsc_threads<2>(500000));  // maximal wraparound pressure

    // Ping-pong: one-way handoff latency (descriptor ring, spinning peers).
    auto* a = new HostShmSpscRing<DsaQoDescriptor, 16>();
    auto* b = new HostShmSpscRing<DsaQoDescriptor, 16>();
    const uint64_t rounds = 100000;
    std::thread echo([&] {
        for (uint64_t i = 0; i < rounds; ++i) {
            DsaQoDescriptor d;
            while (!a->try_pop(d)) spin_pause();
            while (!b->try_push(d)) spin_pause();
        }
    });
    std::vector<double> rtt;
    rtt.reserve(rounds);
    bool ok = true;
    for (uint64_t i = 0; i < rounds; ++i) {
        const DsaQoDescriptor d = make_desc(i);
        const auto t0 = Clock::now();
        while (!a->try_push(d)) spin_pause();
        DsaQoDescriptor r;
        while (!b->try_pop(r)) spin_pause();
        const auto t1 = Clock::now();
        if (!desc_ok(r, i)) ok = false;
        rtt.push_back(static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) / 2.0);
    }
    echo.join();
    delete a;
    delete b;
    std::sort(rtt.begin(), rtt.end());
    const double p50 = rtt[rtt.size() / 2], p99 = rtt[rtt.size() * 99 / 100];
    std::printf("    one-way handoff: p50 = %.0f ns, p99 = %.0f ns (limit 15,000 ns p50)\n", p50, p99);
    CHECK(ok);
    CHECK(p50 < 15000.0);
}

#if defined(__linux__)
static void test_ring_cross_process() {
    std::printf("[4c] SPSC ring across processes via /dev/shm (+ mlock contract)\n");
    using Ring = HostShmSpscRing<DsaQoDescriptor, 32>;
    const ShmQoLayout lay = make_qo_shm_layout<Ring>(64);  // 2 x N payload slots: slot reuse is safe
    const std::string path = "/dev/shm/nefon_pro7_ring_test_" + std::to_string(::getpid());
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
    if (fd < 0) {
        std::printf("    /dev/shm unavailable (errno %d): skipped\n", errno);
        return;
    }
    CHECK(::ftruncate(fd, static_cast<off_t>(lay.total_bytes)) == 0);
    void* mem = ::mmap(nullptr, lay.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    CHECK(mem != MAP_FAILED);
    if (mem == MAP_FAILED) { ::unlink(path.c_str()); return; }

    const MlockResult ml = mlock_region(mem, lay.total_bytes);
    std::printf("    mlock(%llu B): %s (errno %d)\n", static_cast<unsigned long long>(lay.total_bytes),
                ml.ok ? "ok" : "denied by RLIMIT_MEMLOCK / privileges (tolerated)", ml.err);
    CHECK(ml.ok || ml.err == EPERM || ml.err == ENOMEM || ml.err == EAGAIN);

    auto* ring = Ring::init_in_place(static_cast<unsigned char*>(mem) + lay.ring_offset, lay.ring_bytes);
    CHECK(ring != nullptr);
    unsigned char* slab = static_cast<unsigned char*>(mem) + lay.payload_offset;
    const uint64_t items = 200000;

    const pid_t pid = ::fork();
    if (pid == 0) {  // consumer process
        int rc = 0;
        for (uint64_t i = 0; i < items && rc == 0; ++i) {
            DsaQoDescriptor d;
            while (!ring->try_pop(d)) spin_pause();
            if (!desc_ok(d, i) || !validate_descriptor(d, lay.payload_bytes)) { rc = 1; break; }
            // payload written before the release-push must be visible after the acquire-pop
            const unsigned char* p = slab + d.payload_offset;
            for (int k = 0; k < 64; ++k) {
                if (p[k] != static_cast<unsigned char>(i * 31 + static_cast<uint64_t>(k))) rc = 2;
                if (p[kDsaQoPayloadBytes - 1 - static_cast<uint64_t>(k)] != static_cast<unsigned char>(i * 17 + static_cast<uint64_t>(k))) rc = 3;
            }
        }
        ::_exit(rc);
    }
    CHECK(pid > 0);
    for (uint64_t i = 0; i < items; ++i) {
        const DsaQoDescriptor d = make_desc(i);
        unsigned char* p = slab + d.payload_offset;
        for (int k = 0; k < 64; ++k) {
            p[k] = static_cast<unsigned char>(i * 31 + static_cast<uint64_t>(k));
            p[kDsaQoPayloadBytes - 1 - static_cast<uint64_t>(k)] = static_cast<unsigned char>(i * 17 + static_cast<uint64_t>(k));
        }
        while (!ring->try_push(d)) spin_pause();
    }
    int status = -1;
    ::waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    if (ml.ok) munlock_region(mem, lay.total_bytes);
    ::munmap(mem, lay.total_bytes);
    ::unlink(path.c_str());
}
#endif

// ---------------------------------------------------------------------------

int main() {
    test_profiles();
    test_arena_mutations();
    test_pcie();
    test_preflight();
    test_ring_single_thread();
    test_ring_threads();
#if defined(__linux__)
    test_ring_cross_process();
#endif
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    if (g_fail == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAILED\n");
    return 1;
}
