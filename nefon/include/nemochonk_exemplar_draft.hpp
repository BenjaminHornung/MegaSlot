#pragma once
// Exemplar Draft Memory (packet #18): one-shot correction of the DH16 draft head. Nothing is trained, nothing is saved to disk:
// the memory is a ring of the last 256 rejections and also lives on across requests of the same process.
//
// Every rejected MTP draft yields a pair (DH16 input vector x, token the target really emitted). A linear head makes the same
// mistake again when x comes back. The memory keeps the last 256 of these pairs. While drafting, one launch compares the new
// DH16 input with all keys; if the best cosine is above tau and the entry has a good record, its token replaces the draft.
//
// Lossless: verification does not care where a draft comes from, as long as the draft is fixed before the noise of its row is drawn
// (Packet18Proofs.lean: mid_pass_pruning_lossless_when_coupled for greedy and DICE, fixed_draft_exact for the default sampler).
// No extra verify row: the draft token is replaced, not added.
//
// This header is the host side (bookkeeping, scoring, CPU reference): no CUDA/HIP dependency.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::edm {

inline constexpr int kDim = 3072;       // DH16 input width
inline constexpr int kWords = kDim / 4;
inline constexpr int kEntries = 256;
inline constexpr int kRing = 16;        // the last DH16 inputs, row = MTP KV position & 15
inline constexpr float kQuant = 32.0f;  // int8 = round(32 x / rms(x)), saturates at 4 sigma
inline constexpr float kHitProb = 0.90f;

struct Meta {                           // read by the kernel
    int32_t token[kEntries];            // global token id, -1 = empty
    int32_t active[kEntries];           // 0 = matches are reported but the draft is not replaced
};
struct Hit {                            // written by the kernel, one per ring row, mapped host memory
    int32_t entry;                      // best entry above tau or -1
    int32_t base_token;                 // what DH16 alone would have drafted
    float cosine;
    int32_t pad;
};
struct Update {
    int insert_row = -1;                // ring row to copy ...
    int insert_entry = -1;              // ... into this entry
    bool meta_dirty = false;
};
struct Stats {
    uint64_t positions = 0;             // verified positions that had an MTP draft
    uint64_t base_wrong = 0;            // DH16 alone would have been rejected here
    uint64_t repeat_fixable = 0;        // ... and an active entry held the right token (R = repeat_fixable / base_wrong)
    uint64_t overrides = 0, override_gain = 0, override_loss = 0, inserts = 0;
};

class Memory {
public:
    Memory() { clear(); }

    void clear() {
        token_.fill(-1);
        score_.fill(0);
        next_ = 0;
        stats_ = {};
    }

    void fill_meta(Meta& m) const {
        for (int e = 0; e < kEntries; ++e) {
            m.token[e] = token_[static_cast<size_t>(e)];
            m.active[e] = score_[static_cast<size_t>(e)] >= 0 ? 1 : 0;
        }
    }

    // One verify step. ring[(kv_base + j) & 15] belongs to draft position j; truth[j] is the token the target emitted there.
    // n covers the accepted drafts and, if a draft was rejected, the corrected position (always the last one).
    Update observe(const Hit* ring, int kv_base, const int32_t* truth, int n) {
        Update u;
        for (int j = 0; j < n; ++j) {
            const int row = (kv_base + j) & (kRing - 1);
            const Hit& h = ring[row];
            const bool base_ok = h.base_token == truth[j];
            ++stats_.positions;
            stats_.base_wrong += base_ok ? 0u : 1u;
            if (h.entry >= 0 && h.entry < kEntries && token_[static_cast<size_t>(h.entry)] >= 0) {
                const size_t e = static_cast<size_t>(h.entry);
                const bool was_active = score_[e] >= 0, right = token_[e] == truth[j];
                if (was_active) {
                    ++stats_.overrides;
                    stats_.repeat_fixable += (!base_ok && right) ? 1u : 0u;
                    stats_.override_gain += (!base_ok && right) ? 1u : 0u;
                    stats_.override_loss += (base_ok && !right) ? 1u : 0u;
                }
                if (right) {
                    score_[e] = static_cast<int8_t>(std::min<int>(score_[e] + 1, 3));
                } else if (--score_[e] < -1) {  // twice wrong in a row: learn the new token
                    token_[e] = truth[j];
                    score_[e] = 0;
                }
                u.meta_dirty = true;
            } else if (!base_ok) {
                u.insert_row = row;
                u.insert_entry = next_;
                token_[static_cast<size_t>(next_)] = truth[j];
                score_[static_cast<size_t>(next_)] = 0;
                next_ = (next_ + 1) % kEntries;
                ++stats_.inserts;
                u.meta_dirty = true;
            }
        }
        return u;
    }

    const Stats& stats() const noexcept { return stats_; }

private:
    std::array<int32_t, kEntries> token_{};
    std::array<int8_t, kEntries> score_{};
    int next_ = 0;
    Stats stats_{};
};

// ---------------------------------------------------------------------------
// CPU reference of the kernels (tests)
// ---------------------------------------------------------------------------

inline void quantize_cpu(const float* x, int8_t* q) {
    double s = 0.0;
    for (int i = 0; i < kDim; ++i) s += static_cast<double>(x[i]) * x[i];
    const float k = s > 0.0 ? kQuant / static_cast<float>(std::sqrt(s / kDim)) : 0.0f;
    for (int i = 0; i < kDim; ++i) q[i] = static_cast<int8_t>(std::clamp(std::nearbyint(x[i] * k), -127.0f, 127.0f));
}

// keys are stored transposed: byte b of dword w of entry e at [w][e][b], so that one wave reads contiguous memory
inline void insert_cpu(int8_t* keys, const int8_t* q, int entry) {
    for (int w = 0; w < kWords; ++w) std::memcpy(keys + (static_cast<size_t>(w) * kEntries + static_cast<size_t>(entry)) * 4, q + w * 4, 4);
}

inline Hit match_cpu(const int8_t* keys, const Meta& meta, const int8_t* q, float tau, int32_t base_token) {
    Hit h{-1, base_token, -1.0f, 0};
    int best = -1;
    for (int e = 0; e < kEntries; ++e) {
        if (meta.token[e] < 0) continue;
        int32_t a = 0;
        for (int w = 0; w < kWords; ++w)
            for (int b = 0; b < 4; ++b) a += int32_t(keys[(static_cast<size_t>(w) * kEntries + static_cast<size_t>(e)) * 4 + static_cast<size_t>(b)]) * int32_t(q[w * 4 + b]);
        const float c = static_cast<float>(a) * (1.0f / (kQuant * kQuant * static_cast<float>(kDim)));
        if (c > h.cosine) { h.cosine = c; best = e; }
    }
    if (h.cosine > tau) h.entry = best;
    return h;
}

}  // namespace hf::nemochonk::edm
