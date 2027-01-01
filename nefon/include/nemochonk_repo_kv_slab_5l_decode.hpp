#pragma once
// ============================================================================
// Wave-123 C - decode-side helpers for the 5L Repo-KV slab (Op 18 RepoSlabScan).
//
// Pure C++20, no HIP, no engine state: the DSA mixer in nemochonk_engine.cu and the
// CPU test share exactly these functions, so the window and the eligibility that run
// live are the ones that are verified offline.
//
// Bug 1 (W123-B handoff, [C]): the decode hook passed the session blueprint window
// [past_len, past_len + M) to Op 18, which scanned M slab rows (1..4!) at an offset
// that is a session position. Slab rows live in their own HBM2 bank indexed
// [0, repo_tokens); the whole mounted slab is the only window that makes sense.
//
// Bug 2 ([C]): the hook additionally required pro7_remote(total_pos), i.e. a session
// past the Pro VII crossover, so an ordinary chat never queried the slab. The mixer now
// serves both regimes: long/spilled sessions (unchanged path, Bug 1 fixed) and
// short/hot XTX sessions (session MQA with LSE export + Op 18 + online-LSE merge).
//
// Default NEFON_PRO7_REPO_KV_SLAB_5L=0: nothing is ever mounted or acquired, the
// client publishes query_active == 0 and every helper below is reached only after
// that single atomic load, so the unarmed path is unchanged.
// ============================================================================

#include <cstdint>

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"
#include "nemochonk_repo_kv_slab_5l.hpp"

namespace hf::nemochonk::repo_kv_slab_5l::decode {

namespace ps = hf::pro7_sidecar;

// The whole mounted slab. `meta` is the client's mount snapshot (num_tokens == repo_tokens).
inline constexpr ps::Pro7LiveMemCardSpan query_window(const ps::Pro7RepoSlabMeta& meta) noexcept {
    return ps::Pro7LiveMemCardSpan{0u, meta.num_tokens, ps::kLiveMemFlagBosStripped, 0.f};
}

// True when `w` is exactly [0, meta.num_tokens) of a mounted slab whose `layer` is complete.
// The client re-checks the bound under its mutex before any RPC; this only filters early.
inline constexpr bool window_ok(const ps::Pro7LiveMemCardSpan& w, const ps::Pro7RepoSlabMeta& meta,
                                uint32_t layer) noexcept {
    return meta.slab_id != 0u && meta.num_tokens != 0u && w.tok_offset == 0u &&
           w.tok_len == meta.num_tokens && (w.flags & ps::kLiveMemFlagBosStripped) != 0u &&
           ps::is_repo_slab_qo(layer) && (meta.valid_layers_mask & (1u << layer)) != 0u;
}

// Slot-0 acquisition publishes the queryable layer mask (valid_layers_mask). The mixer reads it
// once per DSA layer; qo 3..7 are the five slab layers.
inline constexpr bool layer_armed(uint32_t query_active, int qo) noexcept {
    return query_active != 0u && qo >= 0 && is_5l_qo(static_cast<uint32_t>(qo)) &&
           (query_active & (1u << static_cast<uint32_t>(qo))) != 0u;
}

// Per-step regime. `pro7_remote` is the engine's crossover test for total_pos.
struct Regime {
    bool long_session;    // spilled session: Pro VII attend + merge, then the slab scan
    bool short_session;   // hot XTX session: local MQA with LSE export, then the slab scan
};

inline constexpr Regime regime(bool layer_armed, bool pro7_remote, bool capturing,
                               int M, bool solo) noexcept {
    const bool shape = layer_armed && !capturing && solo && M >= 1 &&
                       M <= static_cast<int>(ps::kMaxDecodeM);
    return Regime{shape && pro7_remote, shape && !pro7_remote};
}

// While a slab is acquired the DSA mixer issues a host RPC on every step, so graphs that bake the
// mixer in (M=1 per-block / whole-pass, M=2..7 verify) must not be replayed: their host code never
// runs again. One atomic load answers this; the graph caches stay valid and resume on release.
inline constexpr bool graphs_blocked(uint32_t query_active) noexcept { return query_active != 0u; }

static_assert(kLayerMask5L == 0xF8u);
static_assert(is_5l_qo(3u) && is_5l_qo(7u) && !is_5l_qo(2u) && !is_5l_qo(8u));
static_assert(ps::kRepoSlabFirstQo == 3u && ps::kRepoSlabLayers == 5u);

} // namespace hf::nemochonk::repo_kv_slab_5l::decode
