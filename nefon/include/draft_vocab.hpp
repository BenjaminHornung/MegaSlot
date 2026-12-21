#pragma once

#include "env_compat.hpp"

// Curated draft vocabulary for speculative draft heads (PolyStrata).
//
// PolyStrata measured that the classic "top-N prefix" cutoff of the draft LM-head
// (rows 0..65535) collapses speculative acceptance, because the rows that matter for
// EN+DE+CJK+code text are spread over the whole 248,320-entry Qwen4 vocabulary and the
// control/structure tokens live at >= 248000. A frequency-ranked curated list that keeps
// every single-byte/ASCII/programming/German/common-CJK token *and* all special/control
// tokens keeps acceptance at the exact-verify level while shrinking the draft LM-head
// gather by ~2.3x (248,320 -> ~106,496 rows).
//
// File format (produced by tools/build_draft_vocab.py):
//   raw little-endian int32 token IDs, no header, sorted ascending, deduplicated.
//   4 * count bytes, count in [1, vocab_size].
//
// This header is host-only (no CUDA/HIP includes) so the loader, the validation and the
// remap tables are unit-testable on a CPU-only build. Device copies are plain
// cudaMemcpy{HostToDevice} of ids() (d_draft_to_full) and full_to_draft() (optional).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace hf {
namespace draft {

// Result of a load/validation pass. Kept as an enum (not exceptions) so the generator,
// the server CLI and the tests can all report the same precise failure.
enum class VocabFileStatus {
    Ok = 0,
    Empty,        // zero-length file / zero entries
    BadSize,      // byte count is not a multiple of sizeof(int32_t)
    TooLarge,     // more entries than the vocabulary has
    OutOfRange,   // id < 0 or id >= vocab_size
    Duplicate,    // same id twice (only rejected when allow_duplicates == false)
    NotSorted,    // strictly ascending order required but violated
    BothSides,    // file and in-memory list supplied at once
    IoError,      // open/read/seek failed
};

inline const char* vocab_file_status_name(VocabFileStatus s) {
    switch (s) {
        case VocabFileStatus::Ok:         return "ok";
        case VocabFileStatus::Empty:      return "empty";
        case VocabFileStatus::BadSize:    return "bad_size";
        case VocabFileStatus::TooLarge:   return "too_large";
        case VocabFileStatus::OutOfRange: return "out_of_range";
        case VocabFileStatus::Duplicate:  return "duplicate";
        case VocabFileStatus::NotSorted:  return "not_sorted";
        case VocabFileStatus::BothSides:  return "both_sides";
        case VocabFileStatus::IoError:    return "io_error";
    }
    return "unknown";
}

// Tuning knobs for the checks and the optional padding to the draft-head row alignment.
struct DraftVocabOptions {
    bool allow_duplicates   = false; // true -> dedupe silently instead of rejecting
    bool require_sorted     = true;  // the generator always emits ascending ids
    bool build_reverse      = true;  // full_to_draft table (4 B * vocab_size)
    int  min_entries        = 1;     // reject trivially small lists (the tool uses 4096)
    int  align_to           = 128;   // pad the *row count* to this multiple with -1 sinks
};                                   // (0/1 disables; padding keeps GEMV tiles full)

// A curated, validated draft vocabulary.
//
//   ids()            draft row -> full-vocab token ID   (d_draft_to_full on the device)
//   full_to_draft()  full-vocab ID -> draft row, -1 when not curated (host O(1) lookup)
//
// Row order is the file order = frequency rank, so the first rows are the ones a draft
// head should seed first. `aligned_rows()` is the row count after align_to padding; the
// padding rows decode to the -1 sentinel and must be skipped by kernels (the reference
// helpers below do exactly that).
class DraftVocab {
public:
    DraftVocab() = default;

    // ---- construction ---------------------------------------------------------------

    static DraftVocab from_ids(const std::vector<int32_t>& ids,
                               int vocab_size,
                               const DraftVocabOptions& opt,
                               VocabFileStatus* status,
                               std::string* detail = nullptr) {
        DraftVocab out;
        out.vocab_size_ = vocab_size;
        out.align_to_ = opt.align_to;
        out.parse_into(ids.data(), ids.size(), vocab_size, opt, status, detail);
        return out;
    }

    // Raw little-endian int32 array in memory (same layout as the .bin file).
    static DraftVocab from_bytes(const void* data,
                                 size_t bytes,
                                 int vocab_size,
                                 const DraftVocabOptions& opt,
                                 VocabFileStatus* status,
                                 std::string* detail = nullptr) {
        DraftVocab out;
        out.vocab_size_ = vocab_size;
        out.align_to_ = opt.align_to;
        if (bytes % sizeof(int32_t) != 0) {
            if (status) *status = VocabFileStatus::BadSize;
            if (detail) {
                *detail = "byte count " + std::to_string(bytes) +
                          " is not a multiple of 4";
            }
            return out;
        }
        // The on-disk format is little-endian; the int32_t load below is a plain memcpy on
        // little-endian hosts and byte-swapped on big-endian ones (no alignment assumption).
        const size_t n = bytes / sizeof(int32_t);
        std::vector<int32_t> ids(n);
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t le = static_cast<uint32_t>(p[4 * i]) |
                                (static_cast<uint32_t>(p[4 * i + 1]) << 8) |
                                (static_cast<uint32_t>(p[4 * i + 2]) << 16) |
                                (static_cast<uint32_t>(p[4 * i + 3]) << 24);
            ids[i] = static_cast<int32_t>(le);
        }
        out.parse_into(ids.data(), ids.size(), vocab_size, opt, status, detail);
        return out;
    }

    // Read `path` and validate it. Never throws; inspect *status on failure.
    static DraftVocab load_file(const std::string& path,
                                int vocab_size,
                                const DraftVocabOptions& opt,
                                VocabFileStatus* status,
                                std::string* detail = nullptr) {
        DraftVocab out;
        out.vocab_size_ = vocab_size;
        out.align_to_ = opt.align_to;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            if (status) *status = VocabFileStatus::IoError;
            if (detail) *detail = "cannot open " + path;
            return out;
        }
        if (std::fseek(f, 0, SEEK_END) != 0) {
            std::fclose(f);
            if (status) *status = VocabFileStatus::IoError;
            if (detail) *detail = "cannot seek " + path;
            return out;
        }
        const long len = std::ftell(f);
        if (len < 0) {
            std::fclose(f);
            if (status) *status = VocabFileStatus::IoError;
            if (detail) *detail = "cannot size " + path;
            return out;
        }
        std::rewind(f);
        std::vector<uint8_t> raw(static_cast<size_t>(len));
        const size_t got = raw.empty() ? 0 : std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        if (got != raw.size()) {
            if (status) *status = VocabFileStatus::IoError;
            if (detail) *detail = "short read on " + path;
            return out;
        }
        out = from_bytes(raw.data(), raw.size(), vocab_size, opt, status, detail);
        if (status && *status == VocabFileStatus::Ok) {
            out.path_ = path;
        }
        return out;
    }

    // ---- queries --------------------------------------------------------------------

    bool empty() const { return ids_.empty(); }
    size_t size() const { return ids_.size(); }
    int vocab_size() const { return vocab_size_; }
    const std::vector<int32_t>& ids() const { return ids_; }
    const std::string& path() const { return path_; }

    // Draft row -> full-vocab ID. Returns -1 for align_to padding rows and out-of-range rows.
    int32_t full_id(size_t draft_row) const {
        return draft_row < ids_.size() ? ids_[draft_row] : -1;
    }

    // Full-vocab ID -> draft row, or -1 when the ID is not curated.
    int32_t index_of(int32_t full_id) const {
        if (full_id < 0 || static_cast<size_t>(full_id) >= full_to_draft_.size()) return -1;
        return full_to_draft_[static_cast<size_t>(full_id)];
    }

    bool contains(int32_t full_id) const { return index_of(full_id) >= 0; }

    const std::vector<int32_t>& full_to_draft() const { return full_to_draft_; }

    // Row count rounded up to align_to (>= size()). Kernels launch over this many rows.
    size_t aligned_rows() const {
        if (align_to_ <= 1) return ids_.size();
        const size_t a = static_cast<size_t>(align_to_);
        return ((ids_.size() + a - 1) / a) * a;
    }

    // Bytes the device remap table needs (int32 per aligned row).
    size_t device_table_bytes() const { return aligned_rows() * sizeof(int32_t); }

    // Fills `dst` with `aligned_rows()` int32 IDs, padding with -1. This is exactly the
    // buffer that is memcpy'd into d_draft_to_full.
    void fill_device_ids(int32_t* dst) const {
        const size_t rows = aligned_rows();
        for (size_t i = 0; i < rows; ++i) {
            dst[i] = i < ids_.size() ? ids_[i] : -1;
        }
    }

    // Expands an ordered draft-row hit list to full-vocab IDs, dropping padding rows.
    std::vector<int64_t> to_full_ids(const std::vector<int32_t>& draft_rows) const {
        std::vector<int64_t> out;
        out.reserve(draft_rows.size());
        for (int32_t r : draft_rows) {
            if (r < 0 || static_cast<size_t>(r) >= ids_.size()) continue;
            out.push_back(static_cast<int64_t>(ids_[static_cast<size_t>(r)]));
        }
        return out;
    }

    void clear() {
        ids_.clear();
        std::vector<int32_t>().swap(full_to_draft_);
        path_.clear();
        vocab_size_ = 0;
        align_to_ = 1;
    }

    // One-line human summary for the startup banner / logs.
    std::string describe() const {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "draft-vocab: %zu curated rows (aligned %zu) of %d",
                      ids_.size(), aligned_rows(), vocab_size_);
        return std::string(buf);
    }

private:
    void parse_into(const int32_t* ids,
                    size_t count,
                    int vocab_size,
                    const DraftVocabOptions& opt,
                    VocabFileStatus* status,
                    std::string* detail) {
        ids_.clear();
        std::vector<int32_t>().swap(full_to_draft_);
        if (status) *status = VocabFileStatus::Ok;
        if (vocab_size <= 0) {
            if (status) *status = VocabFileStatus::OutOfRange;
            if (detail) *detail = "vocab_size must be > 0";
            return;
        }
        if (count == 0 || ids == nullptr) {
            if (status) *status = VocabFileStatus::Empty;
            if (detail) *detail = "no entries";
            return;
        }
        if (count > static_cast<size_t>(vocab_size)) {
            if (status) *status = VocabFileStatus::TooLarge;
            if (detail) {
                *detail = std::to_string(count) + " entries exceed vocab_size " +
                          std::to_string(vocab_size);
            }
            return;
        }
        if (opt.min_entries > 0 && count < static_cast<size_t>(opt.min_entries)) {
            if (status) *status = VocabFileStatus::Empty;
            if (detail) {
                *detail = std::to_string(count) + " entries < min_entries " +
                          std::to_string(opt.min_entries);
            }
            return;
        }

        ids_.reserve(count);
        int32_t prev = -1;
        for (size_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vocab_size) {
                if (status) *status = VocabFileStatus::OutOfRange;
                if (detail) {
                    *detail = "entry " + std::to_string(i) + " = " + std::to_string(id) +
                              " outside [0, " + std::to_string(vocab_size) + ")";
                }
                ids_.clear();
                return;
            }
            if (id == prev) {
                if (!opt.allow_duplicates) {
                    if (status) *status = VocabFileStatus::Duplicate;
                    if (detail) *detail = "duplicate id " + std::to_string(id);
                    ids_.clear();
                    return;
                }
                continue; // dedupe
            }
            if (id < prev) {
                if (opt.require_sorted) {
                    if (status) *status = VocabFileStatus::NotSorted;
                    if (detail) {
                        *detail = "id " + std::to_string(id) + " after " +
                                  std::to_string(prev) + " breaks ascending order";
                    }
                    ids_.clear();
                    return;
                }
                // Unsorted but tolerated: sort + dedupe below.
            }
            // Duplicates can also appear non-adjacently when unsorted.
            ids_.push_back(id);
            prev = id;
        }

        if (!opt.require_sorted) {
            std::sort(ids_.begin(), ids_.end());
            if (!opt.allow_duplicates) {
                for (size_t i = 1; i < ids_.size(); ++i) {
                    if (ids_[i] == ids_[i - 1]) {
                        if (status) *status = VocabFileStatus::Duplicate;
                        if (detail) *detail = "duplicate id " + std::to_string(ids_[i]);
                        ids_.clear();
                        return;
                    }
                }
            } else {
                ids_.erase(std::unique(ids_.begin(), ids_.end()), ids_.end());
            }
        }

        if (opt.build_reverse) {
            full_to_draft_.assign(static_cast<size_t>(vocab_size), -1);
            for (size_t i = 0; i < ids_.size(); ++i) {
                full_to_draft_[static_cast<size_t>(ids_[i])] = static_cast<int32_t>(i);
            }
        }
        if (status) *status = VocabFileStatus::Ok;
    }

    std::vector<int32_t> ids_;          // draft row -> full-vocab token ID
    std::vector<int32_t> full_to_draft_; // full-vocab ID -> draft row (-1 = not curated)
    std::string path_;
    int vocab_size_ = 0;
    int align_to_ = 1;
};

// Adjacent-gap walk used by the load-time gather: groups ascending curated rows into
// [first, last] spans that are worth dequantizing together. `max_gap` caps how many
// non-curated rows may be pulled in between two curated rows, `max_span` caps the span
// length, and `align` snaps both ends of every span to a multiple of itself (the EXL3
// chunk dequantizer requires `n_offset % 128 == 0` and `chunk_n % 128 == 0`, so the Q4_0
// builder passes align = 128 and a max_span that is a multiple of it).
struct DraftRowSpan {
    int32_t first = 0;
    int32_t last = 0;
    int32_t rows() const { return last - first + 1; }
};

inline std::vector<DraftRowSpan> plan_gather_spans(const std::vector<int32_t>& ascending_ids,
                                                   int32_t max_gap = 64,
                                                   int32_t max_span = 4096,
                                                   int32_t align = 1) {
    std::vector<DraftRowSpan> spans;
    if (ascending_ids.empty()) return spans;
    if (max_gap < 0) max_gap = 0;
    if (align < 1) align = 1;
    if (max_span < align) max_span = align;
    max_span = (max_span / align) * align;  // chunk length must stay a multiple of align
    if (max_span < align) max_span = align;

    const auto align_down = [align](int32_t v) { return (v / align) * align; };
    const auto align_up = [align](int32_t v) { return ((v + align - 1) / align) * align; };

    int32_t cur_first = align_down(ascending_ids[0]);
    int32_t cur_end = align_up(ascending_ids[0] + 1);  // exclusive
    for (size_t i = 1; i < ascending_ids.size(); ++i) {
        const int32_t id = ascending_ids[i];
        const int32_t next_first = align_down(id);
        const int32_t next_end = align_up(id + 1);
        const bool gap_ok = (next_first - cur_end) <= max_gap;
        const bool span_ok = (next_end - cur_first) <= max_span;
        if (gap_ok && span_ok) {
            cur_end = next_end;
        } else {
            spans.push_back(DraftRowSpan{cur_first, cur_end - 1});
            cur_first = next_first;
            cur_end = next_end;
        }
    }
    spans.push_back(DraftRowSpan{cur_first, cur_end - 1});
    return spans;
}

// Cached process-wide lookup of the curated file path, mirroring the NEFON_* style used by
// the rest of the fork (CLI flag -> env var -> default "off").
inline const std::string& draft_vocab_env_path() {
    static const std::string path = []() {
        const char* s = hf::env::get("NEFON_DRAFT_VOCAB_FILE");
        return (s != nullptr && *s != '\0') ? std::string(s) : std::string();
    }();
    return path;
}

}  // namespace draft
}  // namespace hf
