#pragma once

// Radeon Pro VII (gfx906, 16 GiB HBM2 / 15,872 MiB static arena) dual-GPU planning for the
// RX 7900 XTX + Pro VII workstation (Opus Packet #17 section 0 / 4a-c / 7, Gemini Deep
// Research 01_dual_gpu_xtx_provii_ubuntu).
//
// 100% header-only C++20, CPU-only (0 CUs, 0 B VRAM, zero CUDA/HIP dependencies, no
// dependency on any other nemochonk header). Namespace: hf::nemochonk::pro7.
//
//   - Pro7ArenaPlan        byte-accurate Profile 1 / 1C / 2 ledgers, fail-closed against the
//                          static 15,872 MiB arena (4M + Role C = 16,638 MiB is rejected),
//                          256 B-aligned offset tables (a profile switch is an offset swap).
//   - PcieLanePolicy       XTX on x16 / Gen4, Pro VII on x4 / Gen4; Q+O link model
//                          (65,536 B per layer and step -> +0.6 % at 4M).
//   - Pro7PreflightCheck   pure-logic Linux Day-1 / Pop!_OS trap validator (gfx1036 iGPU,
//                          sramecc+, HSA_* env, amdgpu.vm_fragment_size, ttm.pages_limit,
//                          io_uring SQPOLL vs COOP/DEFER_TASKRUN).
//   - HostShmSpscRing<T,N> lock-free alignas(64) acquire/release SPSC descriptor ring for
//                          the /dev/shm handoff (+ DSA Q/O and Omni descriptors, mlock contract).
//
// Runtime opt-in (read by the Phase-B wiring, NOT by this header): NEFON_PRO7_DUAL_GPU=1.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace hf {
namespace nemochonk {
namespace pro7 {

// ---------------------------------------------------------------------------
// Constants (Opus Packet #17, verify_packet17.py A4.2)
// ---------------------------------------------------------------------------

inline constexpr uint64_t kMiB = uint64_t{1} << 20;
inline constexpr uint64_t kArenaMiB   = 15872;
inline constexpr uint64_t kArenaBytes = kArenaMiB * kMiB;
inline constexpr uint64_t kTokensPerM = uint64_t{1} << 20;

// DSA: 8 layers x (132 B index + 192 B payload) per token = 2,592 B/token -> 2,592 MiB per 2^20 tokens.
inline constexpr uint64_t kDsaIdxBytesPerToken = 8 * 132;
inline constexpr uint64_t kDsaPayBytesPerToken = 8 * 192;
inline constexpr uint64_t kDsaBytesPerToken    = kDsaIdxBytesPerToken + kDsaPayBytesPerToken;

inline constexpr uint64_t kHybTreeBytes   = 175426765ull;      // ceil((164.3 + 3.0) MiB), 16 heads
inline constexpr uint64_t kRoleCBytes     = 5862630360ull;     // ceil(8 layers x 512 experts x 2*4096*768 x 1.82 bpw / 8)
inline constexpr uint64_t kWorkspaceP1    = 512 * kMiB;
inline constexpr uint64_t kWorkspaceP2    = 2048 * kMiB;
inline constexpr uint64_t kCohereInt8     = 2'150'000'000ull;
inline constexpr uint64_t kPixtralInt8    = 30ull * (4ull * 2048 * 2048 + 3ull * 2048 * 6144);  // 1,635,778,560
inline constexpr uint64_t kVjepa21Fp16    = 600'000'000ull;
inline constexpr uint64_t kVjepa20Fp16    = 644'000'000ull;
inline constexpr uint64_t kEatFp16        = 618'000'000ull;
inline constexpr uint64_t kOpticPakFp16   = 600'000'000ull;    // ViT-L size assumed [H]

inline constexpr uint64_t kOffsetAlign = 256;

inline constexpr double mib(uint64_t bytes) noexcept { return static_cast<double>(bytes) / static_cast<double>(kMiB); }
inline constexpr uint64_t round_mib(uint64_t bytes) noexcept { return (bytes + kMiB / 2) / kMiB; }

// ---------------------------------------------------------------------------
// 1. Static arena ledger
// ---------------------------------------------------------------------------

enum class ProfileKind : uint8_t { Profile1 = 0, Profile1C = 1, Profile2 = 2 };
enum class ItemClass : uint8_t { DsaKv, HybTree, RoleC, Encoder, Workspace };

struct ArenaItem {
    std::string_view name;
    uint64_t         bytes = 0;
    ItemClass        cls   = ItemClass::Workspace;
};

enum class ArenaReject : uint8_t {
    None = 0,
    Empty,
    ZeroItem,
    DuplicateItem,
    Overflow,
    BadContext,     // ctx_tokens == 0 or absurd
    KindMismatch,   // item set does not match the profile kind
    OverArena,      // total (or aligned total) exceeds the static arena
};

struct ArenaVerdict {
    bool        ok            = false;
    ArenaReject reason        = ArenaReject::Empty;
    uint64_t    total_bytes   = 0;  // sum of exact item sizes (the packet ledger)
    uint64_t    aligned_bytes = 0;  // end of the 256 B-aligned offset table
    uint64_t    arena_bytes   = 0;
    uint64_t    free_bytes    = 0;  // arena - aligned_bytes (0 when over)
    uint64_t    over_bytes    = 0;  // aligned_bytes - arena (0 when it fits)
};

struct ArenaSlot {
    std::string_view name;
    uint64_t offset = 0;
    uint64_t bytes  = 0;
};

class Pro7ArenaPlan {
public:
    static constexpr uint64_t kMaxCtxTokens = uint64_t{1} << 40;

    // Profile 1: 4M DSA index+KV + HybTree + workspace (11,047 MiB).
    static Pro7ArenaPlan profile1(uint64_t ctx_tokens = 4 * kTokensPerM) {
        Pro7ArenaPlan p(ProfileKind::Profile1, ctx_tokens);
        p.add_kv(ctx_tokens);
        p.add({"DFly3.0-HybTree, 16 heads", kHybTreeBytes, ItemClass::HybTree});
        p.add({"workspace, rings, code", kWorkspaceP1, ItemClass::Workspace});
        return p;
    }
    // Profile 1C: Role C resident (3.5M => 15,342 MiB). Any ctx is accepted structurally;
    // validate() rejects it fail-closed when it no longer fits (4M => 16,638 MiB).
    static Pro7ArenaPlan profile1c(uint64_t ctx_tokens = 7 * kTokensPerM / 2) {
        Pro7ArenaPlan p(ProfileKind::Profile1C, ctx_tokens);
        p.add_kv(ctx_tokens);
        p.add({"DFly3.0-HybTree, 16 heads", kHybTreeBytes, ItemClass::HybTree});
        p.add({"workspace, rings, code", kWorkspaceP1, ItemClass::Workspace});
        p.add({"Role C, all 512 experts of 8 layers", kRoleCBytes, ItemClass::RoleC});
        return p;
    }
    // The packet's rejected request: 4M + HybTree + all of Role C (16,638 MiB).
    static Pro7ArenaPlan profile1_requested_with_role_c() { return profile1c(4 * kTokensPerM); }
    // Profile 2: omni encoders (INT8 / FP16) + 2M index+KV + HybTree (13,358 MiB).
    static Pro7ArenaPlan profile2(uint64_t ctx_tokens = 2 * kTokensPerM) {
        Pro7ArenaPlan p(ProfileKind::Profile2, ctx_tokens);
        p.add({"Cohere Transcribe 2, INT8", kCohereInt8, ItemClass::Encoder});
        p.add({"Pixtral-30L, INT8", kPixtralInt8, ItemClass::Encoder});
        p.add({"V-JEPA 2.1 ViT-L, FP16", kVjepa21Fp16, ItemClass::Encoder});
        p.add({"V-JEPA 2.0 ViT-L + predictor, FP16", kVjepa20Fp16, ItemClass::Encoder});
        p.add({"EAT-large, FP16", kEatFp16, ItemClass::Encoder});
        p.add({"OpticPak 360, FP16", kOpticPakFp16, ItemClass::Encoder});
        p.add_kv(ctx_tokens);
        p.add({"DFly3.0-HybTree, 16 heads", kHybTreeBytes, ItemClass::HybTree});
        p.add({"encoder activations, rings, code", kWorkspaceP2, ItemClass::Workspace});
        return p;
    }

    ProfileKind kind() const noexcept { return kind_; }
    uint64_t ctx_tokens() const noexcept { return ctx_tokens_; }
    const std::vector<ArenaItem>& items() const noexcept { return items_; }

    // Test / fault-injection hook (mutation tests build mislabeled profiles through this).
    void add_item_for_test(const ArenaItem& it) { items_.push_back(it); }
    std::vector<ArenaItem>& mutable_items_for_test() noexcept { return items_; }

    static constexpr uint64_t align_up(uint64_t v) noexcept { return (v + kOffsetAlign - 1) / kOffsetAlign * kOffsetAlign; }

    ArenaVerdict validate(uint64_t arena_bytes = kArenaBytes) const noexcept {
        ArenaVerdict v;
        v.arena_bytes = arena_bytes;
        v.reason = ArenaReject::Empty;
        if (bad_ctx_) { v.reason = ArenaReject::BadContext; return v; }
        if (items_.empty()) return v;
        uint32_t n_kv = 0, n_hyb = 0, n_rc = 0, n_enc = 0, n_ws = 0;
        uint64_t total = 0, aligned = 0;
        for (size_t i = 0; i < items_.size(); ++i) {
            const ArenaItem& it = items_[i];
            if (it.bytes == 0) { v.reason = ArenaReject::ZeroItem; return v; }
            for (size_t j = 0; j < i; ++j) {
                if (items_[j].name == it.name) { v.reason = ArenaReject::DuplicateItem; return v; }
            }
            if (it.bytes > UINT64_MAX - total || align_up(it.bytes) > UINT64_MAX - aligned) {
                v.reason = ArenaReject::Overflow;
                return v;
            }
            total += it.bytes;
            aligned += align_up(it.bytes);
            switch (it.cls) {
                case ItemClass::DsaKv:     ++n_kv; break;
                case ItemClass::HybTree:   ++n_hyb; break;
                case ItemClass::RoleC:     ++n_rc; break;
                case ItemClass::Encoder:   ++n_enc; break;
                case ItemClass::Workspace: ++n_ws; break;
            }
        }
        v.total_bytes   = total;
        v.aligned_bytes = aligned;
        bool shape = (n_kv == 1 && n_hyb == 1 && n_ws == 1);
        switch (kind_) {
            case ProfileKind::Profile1:  shape = shape && n_rc == 0 && n_enc == 0; break;
            case ProfileKind::Profile1C: shape = shape && n_rc == 1 && n_enc == 0; break;
            case ProfileKind::Profile2:  shape = shape && n_rc == 0 && n_enc >= 1; break;
        }
        if (!shape) { v.reason = ArenaReject::KindMismatch; return v; }
        if (aligned > arena_bytes) {
            v.reason     = ArenaReject::OverArena;
            v.over_bytes = aligned - arena_bytes;
            return v;
        }
        v.ok         = true;
        v.reason     = ArenaReject::None;
        v.free_bytes = arena_bytes - aligned;
        return v;
    }

    // Offset table inside the single static arena; empty when the plan does not validate.
    std::vector<ArenaSlot> layout(uint64_t arena_bytes = kArenaBytes) const {
        std::vector<ArenaSlot> out;
        if (!validate(arena_bytes).ok) return out;
        uint64_t off = 0;
        for (const ArenaItem& it : items_) {
            out.push_back({it.name, off, it.bytes});
            off += align_up(it.bytes);
        }
        return out;
    }

    // Longest context (tokens) such that the profile still fits the arena (kind-aware).
    static uint64_t max_context_tokens(ProfileKind kind, uint64_t arena_bytes = kArenaBytes) noexcept {
        uint64_t fixed = align_up(kHybTreeBytes) + align_up(kWorkspaceP1);
        if (kind == ProfileKind::Profile1C) fixed += align_up(kRoleCBytes);
        if (kind == ProfileKind::Profile2) return 0;  // encoder-bound: use profile2() directly
        if (arena_bytes <= fixed) return 0;
        // KV item is 256 B aligned: largest t with align_up(t * 2592) <= arena - fixed.
        const uint64_t room = arena_bytes - fixed;
        return room / kDsaBytesPerToken;  // 2,592 is a multiple of 32, floor is then tight within 1 token
    }

private:
    Pro7ArenaPlan(ProfileKind k, uint64_t ctx) : kind_(k), ctx_tokens_(ctx) {}

    void add(const ArenaItem& it) { items_.push_back(it); }
    void add_kv(uint64_t ctx) {
        if (ctx == 0 || ctx > kMaxCtxTokens) {
            bad_ctx_ = true;
            return;
        }
        add({"DSA index + KV, all 8 layers", ctx * kDsaBytesPerToken, ItemClass::DsaKv});
    }

    ProfileKind kind_;
    uint64_t    ctx_tokens_ = 0;
    bool        bad_ctx_    = false;
    std::vector<ArenaItem> items_;
};

// ---------------------------------------------------------------------------
// 2. PCIe lane policy + Q/O link model
// ---------------------------------------------------------------------------

struct PcieLink {
    uint32_t width = 0;      // negotiated lanes (LnkSta)
    uint32_t gts   = 0;      // negotiated GT/s (16 = Gen4)
};

enum class PcieReject : uint8_t {
    None = 0,
    XtxNotX16,
    Pro7NotX4,
    LanesSwapped,   // XTX on x4 and Pro VII on x16
    XtxDowntrained,
    Pro7Downtrained,
};

struct PcieVerdict {
    bool       ok     = false;
    PcieReject reason = PcieReject::XtxNotX16;
};

struct PcieLanePolicy {
    static constexpr uint32_t kXtxWidth = 16;
    static constexpr uint32_t kPro7Width = 4;
    static constexpr uint32_t kGen4Gts = 16;

    // XTX must sit on x16 (cold-KV prefill needs it: x8 caps at 4,133 tok/s), the Pro VII on x4.
    static PcieVerdict validate(const PcieLink& xtx, const PcieLink& pro7, bool allow_wider_pro7 = false) noexcept {
        PcieVerdict v;
        if (xtx.width == kPro7Width && pro7.width == kXtxWidth) { v.reason = PcieReject::LanesSwapped; return v; }
        if (xtx.width != kXtxWidth) { v.reason = PcieReject::XtxNotX16; return v; }
        if (allow_wider_pro7 ? pro7.width < kPro7Width : pro7.width != kPro7Width) {
            v.reason = PcieReject::Pro7NotX4;
            return v;
        }
        if (xtx.gts < kGen4Gts) { v.reason = PcieReject::XtxDowntrained; return v; }
        if (pro7.gts < kGen4Gts) { v.reason = PcieReject::Pro7Downtrained; return v; }
        v.ok = true;
        v.reason = PcieReject::None;
        return v;
    }
};

// Link constants and step model of verify_packet17.py A4.1 (decode at 4M, 4 rows per step).
struct LinkParams {
    double bytes_per_s = 0;
    double hop_ms      = 0;
};
inline constexpr LinkParams kChipsetX4{6.2e9, 0.019};
inline constexpr LinkParams kCpuX8{13e9, 0.015};

struct Pro7QoModel {
    static constexpr uint32_t kRows = 4, kHeads = 16, kHeadDim = 256, kDtypeBytes = 2, kDsaLayers = 8;
    static constexpr double   kStepMs = 13.11;      // XTX base step
    static constexpr double   kCardKernelMs = 0.06;  // attention kernel per layer on the Pro VII
    static constexpr uint64_t kN4M = uint64_t{1} << 22;

    // One direction (Q or O): rows x heads x head_dim x fp16 = 32,768 B.
    static constexpr uint64_t q_bytes() noexcept { return uint64_t{kRows} * kHeads * kHeadDim * kDtypeBytes; }
    // Q + O per layer and step: 65,536 B (the "65.5 KB").
    static constexpr uint64_t qo_bytes_per_layer_step() noexcept { return 2 * q_bytes(); }
    static constexpr uint64_t qo_bytes_per_step() noexcept { return qo_bytes_per_layer_step() * kDsaLayers; }

    // Extra step time when the whole DSA attention runs on the Pro VII (queries out, results back).
    static double whole_attention_extra_ms(const LinkParams& l) noexcept {
        return kDsaLayers * (2.0 * l.hop_ms + 2.0 * static_cast<double>(q_bytes()) / l.bytes_per_s * 1e3 + kCardKernelMs);
    }
    // Index scan time of the 4M keys on the card (bandwidth bound).
    static double scan_ms() noexcept {
        const double bw = 0.9 * 1024e9;
        const double bw_ms = static_cast<double>(kN4M * kDsaIdxBytesPerToken) / bw * 1e3;
        const double mac_ms = static_cast<double>(kN4M) * 8 * 4 * 128 * 4 / (0.6 * 26.2e12) * 1e3;
        return std::max(bw_ms, mac_ms);
    }
    static double step_ms(const LinkParams& l) noexcept { return kStepMs + scan_ms() + whole_attention_extra_ms(l); }
    // Slowdown of a Pro VII on x4 relative to x8 for the whole-attention design (+0.6 % at 4M).
    static double x4_vs_x8_overhead() noexcept { return step_ms(kChipsetX4) / step_ms(kCpuX8) - 1.0; }
    // The rejected alternative: ship the 2,048 selected KV entries to the XTX (per 4-row step).
    static double kv_ship_extra_ms(const LinkParams& l) noexcept {
        const double sel = 2048.0 * static_cast<double>(kDsaPayBytesPerToken);
        return 4.0 * sel / l.bytes_per_s * 1e3;
    }
};

// ---------------------------------------------------------------------------
// 3. Linux Day-1 preflight / Pop!_OS guard (pure logic)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kIoUringSetupSqpoll         = 1u << 1;
inline constexpr uint32_t kIoUringSetupCoopTaskrun    = 1u << 8;
inline constexpr uint32_t kIoUringSetupSingleIssuer   = 1u << 12;
inline constexpr uint32_t kIoUringSetupDeferTaskrun   = 1u << 13;

inline constexpr uint64_t kPinnedHeadroomBytes = uint64_t{1} << 30;  // shm rings + staging above the arena
inline constexpr uint64_t kTtmPageBytes = 4096;

enum class Severity : uint8_t { Warn = 0, Error = 1 };

struct Finding {
    Severity         severity = Severity::Error;
    std::string_view code;
    std::string      message;
};

struct Pro7PreflightInput {
    std::vector<std::string> amd_agents;                          // rocminfo ISA names
    std::vector<std::pair<std::string, std::string>> env;         // variables that are SET (name, value)
    std::string kernel_cmdline;                                   // live /proc/cmdline
    std::string os_id;                                            // /etc/os-release ID ("pop" for Pop!_OS)
    bool        cmdline_is_live_proc = true;                      // false: parsed from a bootloader config file
    uint64_t    hugepage_arena_bytes = kArenaBytes;
    bool        io_uring_in_use      = false;
    uint32_t    io_uring_setup_flags = 0;
};

struct PreflightResult {
    std::vector<Finding> findings;
    bool ok() const noexcept {
        for (const Finding& f : findings) {
            if (f.severity == Severity::Error) return false;
        }
        return true;
    }
    bool has(std::string_view code) const noexcept {
        for (const Finding& f : findings) {
            if (f.code == code) return true;
        }
        return false;
    }
    size_t errors() const noexcept {
        size_t n = 0;
        for (const Finding& f : findings) n += f.severity == Severity::Error ? 1u : 0u;
        return n;
    }
};

namespace detail {

inline bool starts_with(std::string_view s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

// Last occurrence of `key` wins (kernel semantics for repeated module parameters).
// Returns false when absent; a bare flag yields an empty value.
inline bool cmdline_get(std::string_view cmdline, std::string_view key, std::string_view& value) noexcept {
    bool found = false;
    size_t i = 0;
    while (i < cmdline.size()) {
        while (i < cmdline.size() && (cmdline[i] == ' ' || cmdline[i] == '\t' || cmdline[i] == '\n')) ++i;
        const size_t b = i;
        while (i < cmdline.size() && cmdline[i] != ' ' && cmdline[i] != '\t' && cmdline[i] != '\n') ++i;
        const std::string_view tok = cmdline.substr(b, i - b);
        if (tok.empty()) continue;
        const size_t eq = tok.find('=');
        const std::string_view k = tok.substr(0, eq);
        if (k == key) {
            found = true;
            value = (eq == std::string_view::npos) ? std::string_view{} : tok.substr(eq + 1);
        }
    }
    return found;
}

inline bool parse_u64(std::string_view s, uint64_t& out) noexcept {
    if (s.empty() || s.size() > 19) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<uint64_t>(c - '0');
    }
    out = v;
    return true;
}

}  // namespace detail

struct Pro7PreflightCheck {
    static PreflightResult run(const Pro7PreflightInput& in) {
        PreflightResult r;
        auto err = [&](std::string_view code, std::string msg) { r.findings.push_back({Severity::Error, code, std::move(msg)}); };
        auto warn = [&](std::string_view code, std::string msg) { r.findings.push_back({Severity::Warn, code, std::move(msg)}); };

        // --- agents ----------------------------------------------------------------------
        size_t n_906 = 0, n_1100 = 0;
        bool igpu = false;
        const std::string* gfx906 = nullptr;
        for (const std::string& a : in.amd_agents) {
            if (detail::starts_with(a, "gfx906")) { ++n_906; gfx906 = &a; }
            if (detail::starts_with(a, "gfx1100")) ++n_1100;
            if (detail::starts_with(a, "gfx1036")) igpu = true;
        }
        if (in.amd_agents.size() > 2)
            err("AMD_AGENT_COUNT", "more than 2 AMD agents visible (ROCm/legacy-rocm-build#2936 SIGSEGV in libamdhip64)");
        if (igpu)
            err("IGPU_GFX1036", "7950X3D iGPU (gfx1036) is visible: disable it in the BIOS or mask it with ROCR_VISIBLE_DEVICES");
        if (n_906 != 1) err("NO_GFX906", "exactly one gfx906 (Radeon Pro VII) agent is required");
        if (n_1100 != 1) err("NO_GFX1100", "exactly one gfx1100 (RX 7900 XTX) agent is required");
        if (gfx906) {
            if (gfx906->find("sramecc+") == std::string::npos)
                err("ECC_OFF", "gfx906 must report sramecc+ (HBM2 ECC ON); sramecc- breaks the prebuilt ROCm math libraries");
        }

        // --- environment -----------------------------------------------------------------
        auto env_get = [&](std::string_view name, std::string_view& val) {
            bool f = false;
            for (const auto& kv : in.env) {
                if (kv.first == name) { f = true; val = kv.second; }
            }
            return f;
        };
        std::string_view ev;
        if (env_get("HSA_OVERRIDE_GFX_VERSION", ev))
            err("HSA_OVERRIDE_SET", "HSA_OVERRIDE_GFX_VERSION must be unset (it would mislabel gfx906 / gfx1100)");
        if (!env_get("HSA_USERPTR_FOR_PAGED_MEM", ev) || ev != "0")
            err("HSA_USERPTR", "HSA_USERPTR_FOR_PAGED_MEM must be set to 0");
        if (!env_get("HSA_SVM_FOR_PAGED_MEM", ev) || ev != "0")
            err("HSA_SVM", "HSA_SVM_FOR_PAGED_MEM must be set to 0");

        // --- kernel command line ---------------------------------------------------------
        std::string_view cv;
        if (!detail::cmdline_get(in.kernel_cmdline, "amdgpu.vm_fragment_size", cv) || cv != "9")
            err("VM_FRAGMENT_SIZE", "amdgpu.vm_fragment_size=9 is required");
        {
            uint64_t pages = 0;
            if (!detail::cmdline_get(in.kernel_cmdline, "ttm.pages_limit", cv) || !detail::parse_u64(cv, pages)) {
                err("TTM_PAGES_LIMIT", "ttm.pages_limit=<pages> is required (decimal)");
            } else {
                const uint64_t need = in.hugepage_arena_bytes + kPinnedHeadroomBytes;
                if (pages <= UINT64_MAX / kTtmPageBytes && pages * kTtmPageBytes < need)
                    err("TTM_PAGES_LIMIT", "ttm.pages_limit is below the hugepage arena + pinned headroom");
            }
        }
        if (detail::cmdline_get(in.kernel_cmdline, "amdgpu.ras_enable", cv) && cv == "0")
            err("RAS_DISABLED", "amdgpu.ras_enable=0 turns HBM2 ECC off (sramecc- ISA => math-library segfaults)");
        if (!detail::cmdline_get(in.kernel_cmdline, "pcie_aspm", cv) || cv != "off")
            warn("PCIE_ASPM", "pcie_aspm=off is recommended (ASPM stalls on the chipset x4 link)");
        if (!detail::cmdline_get(in.kernel_cmdline, "iommu", cv) || cv != "pt")
            warn("IOMMU_PT", "iommu=pt is recommended (multi-GPU IOMMU hangs)");

        // --- Pop!_OS guard ---------------------------------------------------------------
        if (in.os_id == "pop" && !in.cmdline_is_live_proc)
            err("POP_CMDLINE_NOT_LIVE",
                "Pop!_OS boots through systemd-boot / kernelstub: verify /proc/cmdline, not /etc/default/grub");

        // --- io_uring --------------------------------------------------------------------
        if (in.io_uring_in_use) {
            const uint32_t f = in.io_uring_setup_flags;
            if ((f & kIoUringSetupSqpoll) && (f & (kIoUringSetupCoopTaskrun | kIoUringSetupDeferTaskrun)))
                err("IOURING_SQPOLL_TASKRUN", "IORING_SETUP_SQPOLL must never be combined with COOP_TASKRUN / DEFER_TASKRUN (-EINVAL)");
            if ((f & kIoUringSetupDeferTaskrun) && !(f & kIoUringSetupSingleIssuer))
                err("IOURING_DEFER_NEEDS_SINGLE_ISSUER", "IORING_SETUP_DEFER_TASKRUN requires IORING_SETUP_SINGLE_ISSUER (-EINVAL)");
        }
        return r;
    }

    // io_uring flag guard on its own (usable at ring-setup time).
    static bool io_uring_flags_valid(uint32_t f) noexcept {
        if ((f & kIoUringSetupSqpoll) && (f & (kIoUringSetupCoopTaskrun | kIoUringSetupDeferTaskrun))) return false;
        if ((f & kIoUringSetupDeferTaskrun) && !(f & kIoUringSetupSingleIssuer)) return false;
        return true;
    }
};

// ---------------------------------------------------------------------------
// 4. Lock-free cache-line aligned SPSC descriptor ring (/dev/shm handoff)
// ---------------------------------------------------------------------------

inline constexpr size_t kCacheLine = 64;

template <class T, size_t N>
class alignas(kCacheLine) HostShmSpscRing {
    static_assert(N >= 2 && (N & (N - 1)) == 0, "N must be a power of two >= 2");
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                  "descriptors placed in shared memory must be trivially copyable");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "ring indices must be lock-free (cross-process safe)");

public:
    static constexpr size_t kCapacity = N;
    static constexpr uint64_t kMask = N - 1;

    // Bytes a /dev/shm mapping needs for one ring.
    static constexpr size_t required_bytes() noexcept { return sizeof(HostShmSpscRing); }

    // Construct in caller-provided (mlock'ed, 64 B aligned) shared memory.
    static HostShmSpscRing* init_in_place(void* mem, size_t bytes) noexcept {
        if (!mem || bytes < sizeof(HostShmSpscRing)) return nullptr;
        if (reinterpret_cast<uintptr_t>(mem) % alignof(HostShmSpscRing) != 0) return nullptr;
        return new (mem) HostShmSpscRing();
    }

    HostShmSpscRing() noexcept {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }
    HostShmSpscRing(const HostShmSpscRing&) = delete;
    HostShmSpscRing& operator=(const HostShmSpscRing&) = delete;

    // Producer side only.
    bool try_push(const T& v) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        if (t - head_cache_ >= N) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (t - head_cache_ >= N) return false;  // full
        }
        std::memcpy(&slots_[t & kMask], &v, sizeof(T));
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    // Consumer side only.
    bool try_pop(T& out) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_cache_) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h == tail_cache_) return false;  // empty
        }
        std::memcpy(&out, &slots_[h & kMask], sizeof(T));
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    // Approximate occupancy (either side, racy by design).
    size_t size_approx() const noexcept {
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t h = head_.load(std::memory_order_acquire);
        return static_cast<size_t>(t - h);
    }

    // Layout introspection for the cache-line contract (checked by the tests).
    static constexpr size_t head_offset() noexcept { return offsetof(HostShmSpscRing, head_); }
    static constexpr size_t tail_offset() noexcept { return offsetof(HostShmSpscRing, tail_); }
    static constexpr size_t slots_offset() noexcept { return offsetof(HostShmSpscRing, slots_); }

private:
    // consumer-owned cache line
    alignas(kCacheLine) std::atomic<uint64_t> head_;
    uint64_t tail_cache_ = 0;
    // producer-owned cache line
    alignas(kCacheLine) std::atomic<uint64_t> tail_;
    uint64_t head_cache_ = 0;
    // payload slots
    alignas(kCacheLine) T slots_[N];
};

// One cache line per descriptor: DSA Q / O hand-off (65,536 B per layer and step = 2 x 32,768 B).
struct alignas(kCacheLine) DsaQoDescriptor {
    uint64_t seq;
    uint64_t payload_offset;  // into the shm payload slab, 64 B aligned
    uint32_t payload_bytes;   // 32,768 per Q or O
    uint32_t layer;
    uint32_t step;
    uint8_t  kind;            // 0 = Q (XTX -> Pro VII), 1 = O (Pro VII -> XTX)
    uint8_t  reserved[19];
    uint64_t checksum;
};
static_assert(sizeof(DsaQoDescriptor) == kCacheLine, "DsaQoDescriptor must be exactly one cache line");
static_assert(std::is_trivially_copyable_v<DsaQoDescriptor>);

// Omni inputs_embeds hand-off descriptor (one cache line).
struct alignas(kCacheLine) OmniEmbedsDescriptor {
    uint64_t seq;
    uint64_t payload_offset;
    uint32_t rows;
    uint32_t cols;
    uint32_t dtype;           // 0 = fp16, 1 = bf16, 2 = fp32
    uint32_t flags;
    uint64_t reserved[3];
    uint64_t checksum;
};
static_assert(sizeof(OmniEmbedsDescriptor) == kCacheLine, "OmniEmbedsDescriptor must be exactly one cache line");
static_assert(std::is_trivially_copyable_v<OmniEmbedsDescriptor>);

inline constexpr uint32_t kDsaQoPayloadBytes = static_cast<uint32_t>(Pro7QoModel::q_bytes());  // 32,768

// Bounds / alignment contract for descriptors read from shared memory (the peer is untrusted).
inline bool validate_descriptor(const DsaQoDescriptor& d, uint64_t slab_bytes) noexcept {
    if (d.kind > 1 || d.payload_bytes != kDsaQoPayloadBytes || d.layer >= Pro7QoModel::kDsaLayers) return false;
    if (d.payload_offset % kCacheLine != 0) return false;
    return d.payload_offset <= slab_bytes && d.payload_bytes <= slab_bytes - d.payload_offset;
}
inline bool validate_descriptor(const OmniEmbedsDescriptor& d, uint64_t slab_bytes) noexcept {
    if (d.dtype > 2 || d.rows == 0 || d.cols == 0) return false;
    const uint64_t elt = d.dtype == 2 ? 4u : 2u;
    const uint64_t elems = uint64_t{d.rows} * d.cols;  // < 2^64: both factors < 2^32
    if (elems > UINT64_MAX / elt) return false;
    const uint64_t bytes = elems * elt;
    if (d.payload_offset % kCacheLine != 0) return false;
    return d.payload_offset <= slab_bytes && bytes <= slab_bytes - d.payload_offset;
}

// Layout of one /dev/shm region: [ring][payload slab], both page aligned.
struct ShmQoLayout {
    uint64_t ring_offset    = 0;
    uint64_t ring_bytes     = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_bytes  = 0;
    uint64_t total_bytes    = 0;
};
template <class Ring>
inline ShmQoLayout make_qo_shm_layout(uint32_t payload_slots) noexcept {
    constexpr uint64_t kPage = 4096;
    auto up = [](uint64_t v) { return (v + kPage - 1) / kPage * kPage; };
    ShmQoLayout l;
    l.ring_offset    = 0;
    l.ring_bytes     = up(Ring::required_bytes());
    l.payload_offset = l.ring_bytes;
    l.payload_bytes  = up(uint64_t{payload_slots} * kDsaQoPayloadBytes);
    l.total_bytes    = l.payload_offset + l.payload_bytes;
    return l;
}

// mlock() contract for the shared mapping: the region must be resident before the first push.
struct MlockResult {
    bool ok  = false;
    int  err = 0;
};
inline MlockResult mlock_region(void* p, size_t n) noexcept {
#if defined(__linux__)
    if (::mlock(p, n) == 0) return {true, 0};
    return {false, errno};
#else
    (void)p;
    (void)n;
    return {false, ENOSYS};
#endif
}
inline void munlock_region(void* p, size_t n) noexcept {
#if defined(__linux__)
    ::munlock(p, n);
#else
    (void)p;
    (void)n;
#endif
}

}  // namespace pro7
}  // namespace nemochonk
}  // namespace hf
