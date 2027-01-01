#pragma once
// ============================================================================
// Native-Linux pack / B: KV mirror in the idle prefill scratch (NEFON_KV_SCRATCH_MIRROR=1)
//
// With the DSA KV in pinned host memory every decode pass gathers its top-2048 rows over PCIe, and for
// M >= 2 it first sorts and de-duplicates them: 14 extra kernels per DSA layer, 112 per pass.
// The super-batch residual buffers (rows max_chunk_ .. M_wide) are written by the super-batch prefill only.
// During decode and during chunks of up to max_chunk_ tokens they are idle: 162 MiB at M_wide = 8192, FP24.
// This class keeps a copy of the first `rows()` KV rows there: 73,728 without any extra VRAM. Every MiB added with
// NEFON_KV_SCRATCH_MIRROR_EXTRA_MIB is one more span, 448 MiB are enough for 262,144 rows.
//
// Two copies exist, host (master at rest) and mirror (used while active). The invariants:
//   I1  mirror rows [0, valid_hi) equal the logical KV
//   I2  host rows outside [dirty_lo, dirty_hi) equal the logical KV; the dirty range is empty when inactive
//   I3  0 <= dirty_lo <= dirty_hi, and dirty rows are valid in the mirror up to the current position
// Pure C++, no HIP: the engine performs the copies this class asks for.
// ============================================================================
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk {

class KvScratchMirror {
public:
    static constexpr int kMaxLayers = 16;
    static constexpr int kRowAlign = 256; // rows() is a multiple of one prefix block

    struct Span { uint8_t* base = nullptr; size_t bytes = 0; };
    struct Range { int lo = 0, hi = 0; bool empty() const noexcept { return hi <= lo; } int rows() const noexcept { return hi > lo ? hi - lo : 0; } };

    // Largest R such that n_layers segments of R rows fit into the spans (one segment never crosses a span).
    static int plan_rows(const std::vector<Span>& spans, int n_layers, size_t row_bytes) noexcept {
        if (n_layers <= 0 || n_layers > kMaxLayers || row_bytes == 0) return 0;
        int best = 0;
        for (const Span& s : spans) {
            for (int k = 1; k <= n_layers; ++k) {
                const size_t r = (s.bytes / size_t(k) / row_bytes / kRowAlign) * kRowAlign;
                if (r <= size_t(best) || r > size_t(1) << 30) continue;
                int fit = 0;
                for (const Span& t : spans) fit += int(std::min<size_t>(size_t(n_layers), t.bytes / (r * row_bytes)));
                if (fit >= n_layers) best = int(r);
            }
        }
        return best;
    }

    // Returns false (and stays disabled) if fewer than min_rows fit.
    bool init(const std::vector<Span>& spans, int n_layers, size_t row_bytes, int min_rows) noexcept {
        *this = KvScratchMirror{};
        const int r = plan_rows(spans, n_layers, row_bytes);
        if (r < std::max(kRowAlign, min_rows)) return false;
        int q = 0;
        for (const Span& s : spans)
            for (size_t off = 0; q < n_layers && off + size_t(r) * row_bytes <= s.bytes; off += size_t(r) * row_bytes)
                layer_[size_t(q++)] = s.base + off;
        if (q < n_layers) return false;
        rows_ = r;
        n_layers_ = n_layers;
        row_bytes_ = row_bytes;
        return true;
    }

    bool enabled() const noexcept { return rows_ > 0; }
    bool active() const noexcept { return active_; }
    int rows() const noexcept { return rows_; }
    int layers() const noexcept { return n_layers_; }
    uint8_t* layer(int q) const noexcept { return (q >= 0 && q < n_layers_) ? layer_[size_t(q)] : nullptr; }
    Range dirty() const noexcept { return dirty_; }
    int valid_rows() const noexcept { return valid_hi_; }

    bool fits(int past, int m) const noexcept { return enabled() && past >= 0 && m >= 0 && past + m <= rows_; }

    // Wave-109 E: pure init/step eligibility predicates covering solo B=1 AND W49A B=4 solo hot-tier mode.
    static constexpr bool eligible_for_init(
        bool dsa_kv_is_host,
        bool batch_slab_mode,
        int max_batch_slots,
        bool w49a_batch_decode,
        bool hot_vram_tier_active,
        bool solo_b4_enabled,
        bool audit_enabled,
        bool cpu_mqa_explicit,
        int num_dsa_layers,
        int m_wide,
        int keep) noexcept
    {
        const bool batch_ok = (max_batch_slots <= 1) ||
                              (solo_b4_enabled && w49a_batch_decode && hot_vram_tier_active);
        return dsa_kv_is_host && !batch_slab_mode && batch_ok && !audit_enabled &&
               !cpu_mqa_explicit && num_dsa_layers > 0 && num_dsa_layers <= kMaxLayers &&
               m_wide > keep;
    }

    // Wave-110 Track D: why a pass did not use the mirror (same inputs / evaluation order as
    // eligible_for_step, so the live /health telemetry and the unit tests pin one truth table).
    enum class StepBlocker : uint8_t {
        None = 0, Disabled, DoesNotFit, MOverKeep, NoHostKv, NoDevKv, RowOffset, GuestMode,
        Pageable8m, CpuMqa, BatchSlab, OtherSlotActive, RingSlot, BatchPacket,
        LastkvRouting
    };

    static constexpr const char* step_blocker_name(StepBlocker b) noexcept {
        switch (b) {
            case StepBlocker::None: return "none";
            case StepBlocker::Disabled: return "disabled";
            case StepBlocker::DoesNotFit: return "does_not_fit";
            case StepBlocker::MOverKeep: return "m_over_keep";
            case StepBlocker::NoHostKv: return "no_host_kv";
            case StepBlocker::NoDevKv: return "no_dev_kv";
            case StepBlocker::RowOffset: return "row_offset";
            case StepBlocker::GuestMode: return "guest_mode";
            case StepBlocker::Pageable8m: return "pageable_8m_spilled";
            case StepBlocker::CpuMqa: return "cpu_mqa";
            case StepBlocker::BatchSlab: return "batch_slab";
            case StepBlocker::OtherSlotActive: return "other_batch_slot_active";
            case StepBlocker::RingSlot: return "gdp_ring_slot";
            case StepBlocker::BatchPacket: return "batch_packet";
            case StepBlocker::LastkvRouting: return "lastkv_routing";
        }
        return "unknown";
    }

    static constexpr StepBlocker step_blocker(
        bool mirror_enabled,
        bool fits_past_plus_m,
        int m,
        int keep_rows,
        bool has_host_kv,
        bool has_dev_kv,
        bool kv_row_offset_zero,
        bool in_guest_mode,
        bool pageable_8m_active,
        bool cpu_mqa_active,
        bool batch_slab_mode,
        bool other_batch_slot_active,
        int gdp_ring_slot,
        bool is_batch_pkt_null) noexcept
    {
        if (!mirror_enabled) return StepBlocker::Disabled;
        if (!fits_past_plus_m) return StepBlocker::DoesNotFit;
        if (m > keep_rows) return StepBlocker::MOverKeep;
        if (!has_host_kv) return StepBlocker::NoHostKv;
        if (!has_dev_kv) return StepBlocker::NoDevKv;
        if (!kv_row_offset_zero) return StepBlocker::RowOffset;
        if (in_guest_mode) return StepBlocker::GuestMode;
        if (pageable_8m_active) return StepBlocker::Pageable8m;
        if (cpu_mqa_active) return StepBlocker::CpuMqa;
        if (batch_slab_mode) return StepBlocker::BatchSlab;
        if (other_batch_slot_active) return StepBlocker::OtherSlotActive;
        if (gdp_ring_slot != 0) return StepBlocker::RingSlot;
        if (!is_batch_pkt_null) return StepBlocker::BatchPacket;
        return StepBlocker::None;
    }

    static constexpr bool eligible_for_step(
        bool mirror_enabled,
        bool fits_past_plus_m,
        int m,
        int keep_rows,
        bool has_host_kv,
        bool has_dev_kv,
        bool kv_row_offset_zero,
        bool in_guest_mode,
        bool pageable_8m_active,
        bool cpu_mqa_active,
        bool batch_slab_mode,
        bool other_batch_slot_active,
        int gdp_ring_slot,
        bool is_batch_pkt_null) noexcept
    {
        return step_blocker(mirror_enabled, fits_past_plus_m, m, keep_rows, has_host_kv, has_dev_kv,
                            kv_row_offset_zero, in_guest_mode, pageable_8m_active, cpu_mqa_active,
                            batch_slab_mode, other_batch_slot_active, gdp_ring_slot,
                            is_batch_pkt_null) == StepBlocker::None;
    }
    // Switch to the mirror. The caller copies the returned rows host -> mirror before any kernel reads them.
    Range enter(int past) noexcept {
        const Range up{std::min(valid_hi_, past), past};
        valid_hi_ = std::max(valid_hi_, past);
        active_ = true;
        return up.empty() ? Range{} : up;
    }
    // Switch back to the host copy. The caller copies the returned rows mirror -> host before anyone reads them.
    Range leave() noexcept {
        const Range down = active_ ? dirty_ : Range{};
        dirty_ = {};
        active_ = false;
        return down;
    }
    // A forward pass writes rows [pos, pos + m) into whichever copy is active.
    void note_write(int pos, int m) noexcept {
        if (!enabled() || m <= 0) return;
        if (active_) {
            dirty_ = dirty_.empty() ? Range{pos, pos + m} : Range{std::min(dirty_.lo, pos), std::max(dirty_.hi, pos + m)};
            valid_hi_ = pos + m; // rows behind a rewritten position belong to a rejected draft
            dirty_.hi = std::min(dirty_.hi, std::max(valid_hi_, dirty_.lo));
        } else {
            valid_hi_ = std::min(valid_hi_, pos);
        }
    }
    // The scratch behind the mirror is about to be overwritten, or host rows changed behind our back.
    // Call leave() first if active, otherwise the dirty rows are lost.
    void invalidate() noexcept { valid_hi_ = 0; dirty_ = {}; active_ = false; }

private:
    std::array<uint8_t*, kMaxLayers> layer_{};
    int rows_ = 0, n_layers_ = 0;
    size_t row_bytes_ = 0;
    bool active_ = false;
    int valid_hi_ = 0;
    Range dirty_{};
};

} // namespace hf::nemochonk
