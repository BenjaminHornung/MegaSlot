#pragma once
// ============================================================================
// Wave-123 Track B - host half of the in-process 5L Repo-KV slab producer.
//
// NemoChonkEngine::ingest_repo_kv_slab_5l() runs the prefill and owns the tier-aware row source;
// this header owns everything that can be checked without a GPU: admission (KILL-1, size), the
// 256 B -> 240 B row packing and the chunked Op 17 Append stream.
//
// Row formats, identical to the session Op 1 upload (stage_append_chunk_locked):
//   K4V2, 240 B on the wire: [0,128) K 4-bit | [128,192) V 2-bit | [192,208) 8 x FP16 K scale |
//         [208,224) 8 x FP16 V scale | [224,240) 8 x FP16 V zero (0 with EDEN).
//         The engine stores rows at a 256 B stride; the last 16 B are padding and never sent.
//   I4,    72 B: [0,64) 128 nibbles | [64,72) 4 x FP16 group scale. Same stride on both sides.
// ============================================================================

#include "nemochonk_pro7_ipc_client.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace hf::nemochonk::repo_kv_slab_5l {

// Mounted slab as acknowledged by the sidecar: slab_id, num_tokens, generation, resident rows.
using RepoSlab5LMeta = hf::pro7_sidecar::Pro7RepoSlabMeta;

enum class IngestError : uint8_t {
    None = 0,
    Disabled,            // NEFON_PRO7_REPO_KV_SLAB_5L=0
    EmptyTokens,
    UnstrippedBos,       // KILL-1
    ExceedsCapacity,     // more tokens than the mounted slab or the engine context
    TokenCountMismatch,  // fewer tokens than mounted: no layer could ever become valid
    InvalidToken,
    NotMounted,
    NotEmpty,            // rows already resident (finished or aborted ingest): release + mount first
    UnsupportedLayout,   // not K4V2 240/256 B + I4 72 B on 8 DSA layers
    EngineBusy,          // guest run or batch slab mode
    SidecarLost,
    GenerationMismatch,
    AppendRejected,
    Cancelled,
    PrefillFailed,
};

inline constexpr const char* ingest_error_name(IngestError e) noexcept {
    switch (e) {
        case IngestError::None:               return "none";
        case IngestError::Disabled:           return "disabled";
        case IngestError::EmptyTokens:        return "empty_tokens";
        case IngestError::UnstrippedBos:      return "unstripped_bos";
        case IngestError::ExceedsCapacity:    return "exceeds_capacity";
        case IngestError::TokenCountMismatch: return "token_count_mismatch";
        case IngestError::InvalidToken:       return "invalid_token";
        case IngestError::NotMounted:         return "unknown_slab";
        case IngestError::NotEmpty:           return "repo_slab_5l_not_empty";
        case IngestError::UnsupportedLayout:  return "unsupported_kv_layout";
        case IngestError::EngineBusy:         return "engine_busy";
        case IngestError::SidecarLost:        return "repo_slab_5l_unavailable";
        case IngestError::GenerationMismatch: return "generation_mismatch";
        case IngestError::AppendRejected:     return "append_rejected";
        case IngestError::Cancelled:          return "cancelled";
        case IngestError::PrefillFailed:      return "prefill_failed";
    }
    return "unknown";
}

struct IngestResult {
    IngestError error = IngestError::None;
    uint32_t rows_ingested = 0u;      // rows resident on all five layers
    uint32_t generation = 0u;
    uint32_t valid_layers_mask = 0u;
    uint32_t query_layers_mask = 0u;  // stays 0 until slot 0 has acquired the complete slab
    uint32_t append_rpcs = 0u;        // acknowledged
    int32_t  failed_layer = -1;       // qo of the rejected Append
    int64_t  failed_row = -1;
    double   ingest_ms = 0.0;
    bool ok() const noexcept { return error == IngestError::None; }
};

inline IngestError validate_ingest(const RepoSlab5LMeta& meta, std::span<const int32_t> tokens,
                                   int64_t bos_token_id, int64_t vocab_size) noexcept {
    if (tokens.empty()) return IngestError::EmptyTokens;
    if (tokens[0] == bos_token_id) return IngestError::UnstrippedBos;
    if (!meta.slab_id || !meta.generation) return IngestError::NotMounted;
    if (tokens.size() > meta.num_tokens) return IngestError::ExceedsCapacity;
    if (tokens.size() < meta.num_tokens) return IngestError::TokenCountMismatch;
    for (const int32_t t : tokens)
        if (t < 0 || t >= vocab_size) return IngestError::InvalidToken;
    for (const uint32_t n : meta.layer_tokens)
        if (n) return IngestError::NotEmpty;
    return IngestError::None;
}

// Drops the 16 padding bytes of the engine's 256 B rows. False for any other stride.
inline bool pack_k4v2_rows(uint8_t* dst, const uint8_t* src, size_t stride, uint32_t rows) noexcept {
    constexpr size_t kRow = hf::pro7_sidecar::kK4V2RowBytes;
    if (stride == kRow) {
        std::memcpy(dst, src, size_t{rows} * kRow);
    } else if (stride == 256u) {
        pro7_ipc::pack_kv256(dst, src, rows);
    } else {
        return false;
    }
    return true;
}

// Streams rows to the slab while the prefill advances. Any failure is final.
class RepoSlabRowStream {
public:
    RepoSlabRowStream(pro7_ipc::Pro7IpcClient& client, const RepoSlab5LMeta& meta)
        : client_(client), meta_(meta),
          kv_(size_t{kRows} * hf::pro7_sidecar::kK4V2RowBytes),
          idx_(size_t{kRows} * hf::pro7_sidecar::kIdxI4RowBytes) {}

    // source(qo, start, rows, kv_240, idx_72) fills packed rows, false = cannot read them.
    // Sends [next_row(), end) as <= 4,096-row chunks, each on all five layers.
    template <class Source>
    bool advance(uint32_t end, Source&& source) {
        namespace ps = hf::pro7_sidecar;
        if (error_ != IngestError::None) return false;
        if (end < next_ || end > meta_.num_tokens) return fail(IngestError::PrefillFailed, -1, end);
        while (next_ < end) {
            const uint32_t n = std::min(kRows, end - next_);
            const std::span<uint8_t> kv(kv_.data(), size_t{n} * ps::kK4V2RowBytes);
            const std::span<uint8_t> idx(idx_.data(), size_t{n} * ps::kIdxI4RowBytes);
            for (uint32_t i = 0u; i < ps::kRepoSlabLayers; ++i) {
                const uint32_t qo = ps::kRepoSlabFirstQo + i;
                if (!source(qo, next_, n, kv.data(), idx.data()))
                    return fail(IngestError::UnsupportedLayout, static_cast<int32_t>(qo), next_);
                if (!client_.append_repo_slab_5l(meta_, qo, next_, kv, idx))
                    return fail(classify(), static_cast<int32_t>(qo), next_);
                ++rpcs_;
            }
            next_ += n;
        }
        return true;
    }

    bool complete() const noexcept {
        return error_ == IngestError::None && next_ == meta_.num_tokens &&
               meta_.valid_layers_mask == hf::pro7_sidecar::kRepoSlabLayerMask;
    }
    uint32_t next_row() const noexcept { return next_; }
    IngestError error() const noexcept { return error_; }

    void report(IngestResult& r) const noexcept {
        if (r.error == IngestError::None) r.error = error_;
        r.rows_ingested = next_;
        r.generation = meta_.generation;
        r.valid_layers_mask = meta_.valid_layers_mask;
        r.query_layers_mask = client_.repo_slab_5l_query_active();
        r.append_rpcs = rpcs_;
        r.failed_layer = failed_layer_;
        r.failed_row = failed_row_;
    }

private:
    static constexpr uint32_t kRows = 4096u;
    static_assert(kRows == pro7_ipc::kMaxAppendChunkTokens);

    IngestError classify() const noexcept {
        if (!client_.supports_repo_slab_5l()) return IngestError::SidecarLost;
        const auto now = client_.repo_slab_5l_meta();
        return now.slab_id != meta_.slab_id || now.generation != meta_.generation
            ? IngestError::GenerationMismatch : IngestError::AppendRejected;
    }
    bool fail(IngestError e, int32_t layer, int64_t row) noexcept {
        error_ = e;
        failed_layer_ = layer;
        failed_row_ = row;
        return false;
    }

    pro7_ipc::Pro7IpcClient& client_;
    RepoSlab5LMeta meta_;
    std::vector<uint8_t> kv_, idx_;
    uint32_t next_ = 0u, rpcs_ = 0u;
    IngestError error_ = IngestError::None;
    int32_t failed_layer_ = -1;
    int64_t failed_row_ = -1;
};

} // namespace hf::nemochonk::repo_kv_slab_5l
