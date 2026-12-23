#pragma once

// W14-1: Fast-Apply opt-in gate + lazy holder for the file-buffer drafter.
//
// Pure C++20, zero GPU, zero dependencies beyond nemochonk_fast_apply_drafter.hpp
// and env_compat.hpp. When NEFON_FAST_APPLY_DRAFT is unset/falsey the gate does
// zero work and allocates zero heap: no buffers are indexed, enabled() is false,
// and add_buffer/draft are no-ops. When truthy (1/on/true/yes) the drafter and
// scheduler are constructed lazily on first use and all calls forward through.
//
// Env resolution follows repo conventions: hf::env::get() checks MEGASLOT_*
// first, then the legacy NEFON_* spelling.

#include "env_compat.hpp"
#include "nemochonk_fast_apply_drafter.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {

// Returns true when NEFON_FAST_APPLY_DRAFT (or MEGASLOT_FAST_APPLY_DRAFT) is
// set to a truthy token: 1/on/true/yes (case-insensitive). Default is false.
inline bool fast_apply_draft_enabled() noexcept {
    const char* v = hf::env::get("NEFON_FAST_APPLY_DRAFT");
    if (v == nullptr || v[0] == '\0') return false;
    // Lowercase compare against truthy tokens.
    char buf[16];
    size_t n = 0;
    for (const char* p = v; *p != '\0' && n < sizeof(buf) - 1; ++p, ++n) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        buf[n] = c;
    }
    buf[n] = '\0';
    const std::string_view sv(buf, n);
    return sv == "1" || sv == "on" || sv == "true" || sv == "yes";
}

// Lazy opt-in holder for the W14-1 Fast-Apply FileBufferDrafter +
// UnifiedSpecScheduler pair. When the env gate is off, the holder is empty:
// zero heap, zero indexed buffers, all mutating calls are no-ops.
class FastApplyOptIn {
public:
    FastApplyOptIn() = default;

    FastApplyOptIn(const FastApplyOptIn&) = delete;
    FastApplyOptIn& operator=(const FastApplyOptIn&) = delete;

    // True when the env gate is on AND the drafter has been constructed.
    bool enabled() const noexcept { return drafter_ != nullptr; }

    // True when the env gate is on (regardless of construction state).
    bool gate_open() const noexcept { return fast_apply_draft_enabled(); }

    // Lazily construct the drafter+scheduler if the gate is open.
    // Returns true when the drafter is available after this call.
    bool ensure_enabled() {
        if (drafter_) return true;
        if (!fast_apply_draft_enabled()) return false;
        drafter_ = std::make_unique<FileBufferDrafter>();
        scheduler_ = std::make_unique<UnifiedSpecScheduler>();
        return true;
    }

    // Add a file token buffer. No-op when the gate is closed.
    void add_buffer(uint32_t buf_id, std::span<const uint32_t> tokens) {
        if (!ensure_enabled()) return;
        drafter_->add_buffer(buf_id, tokens);
    }

    void add_buffer(uint32_t buf_id, const std::vector<uint32_t>& tokens) {
        if (!ensure_enabled()) return;
        drafter_->add_buffer(buf_id, tokens);
    }

    bool remove_buffer(uint32_t buf_id) {
        if (!ensure_enabled()) return false;
        return drafter_->remove_buffer(buf_id);
    }

    // Propose a deterministic continuation. Returns None when the gate is closed.
    FileBufMatchMode propose_into(std::span<const uint32_t> context,
                                  size_t max_draft,
                                  std::vector<uint32_t>& out,
                                  uint32_t* out_buf_id = nullptr,
                                  size_t* out_cursor_pos = nullptr,
                                  size_t* out_match_len = nullptr) {
        if (!ensure_enabled()) {
            out.clear();
            if (out_buf_id) *out_buf_id = 0;
            if (out_cursor_pos) *out_cursor_pos = 0;
            if (out_match_len) *out_match_len = 0;
            return FileBufMatchMode::None;
        }
        return drafter_->propose_into(context, max_draft, out,
                                       out_buf_id, out_cursor_pos, out_match_len);
    }

    FileBufProposal propose(std::span<const uint32_t> context, size_t max_draft) {
        if (!ensure_enabled()) return FileBufProposal{};
        return drafter_->propose(context, max_draft);
    }

    void on_verify_result(size_t n_drafted, size_t n_accepted,
                          std::optional<uint32_t> following_token = std::nullopt) noexcept {
        if (!drafter_) return;
        drafter_->on_verify_result(n_drafted, n_accepted, following_token);
    }

    // Accessors (nullptr when gate is closed).
    FileBufferDrafter* drafter() noexcept { return drafter_.get(); }
    const FileBufferDrafter* drafter() const noexcept { return drafter_.get(); }
    UnifiedSpecScheduler* scheduler() noexcept { return scheduler_.get(); }
    const UnifiedSpecScheduler* scheduler() const noexcept { return scheduler_.get(); }

    size_t live_buffer_count() const noexcept {
        return drafter_ ? drafter_->live_buffer_count() : 0;
    }
    size_t indexed_posting_count() const noexcept {
        return drafter_ ? drafter_->indexed_posting_count() : 0;
    }

    // Drop all state and return to the zero-work disabled state.
    void reset() noexcept {
        drafter_.reset();
        scheduler_.reset();
    }

private:
    std::unique_ptr<FileBufferDrafter> drafter_;
    std::unique_ptr<UnifiedSpecScheduler> scheduler_;
};

} // namespace nemochonk
} // namespace hf
