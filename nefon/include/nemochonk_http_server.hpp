#pragma once
#include "nemochonk_w124_b4_prefill_turbo.hpp"
#include "nemochonk_w124_idle_sleep.hpp"
#include "nemochonk_w151_a_aql2_async_and_shutdown.hpp"

#include "overthink_penalty.hpp"
#include "env_compat.hpp"
#include "nemochonk_infgram_drafter.hpp"
#ifndef NEFON_INFGRAM_ADAPTER_ONLY
#include "constrained_grammar.hpp"
#include "nemochonk_spec_grammar.hpp"
#include "effort_log.hpp"
#include "evict_planner.hpp"
#include "gpu_telemetry.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_clm_sidecar.hpp"
#include "nemochonk_deltaseam_service.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_w115_b4_spill_idx.hpp" // Wave-115 P0 (BUG 2): per-slot decode clock
#include "nemochonk_omni_shm.hpp"
#include "nemochonk_multiplicity_kv.hpp"   // Wave-77B: MultiplicityShadowConfig for the opt-in shadow telemetry
#include "nemochonk_specdepth_policy.hpp"  // Wave-92 Part A: Entropy-Coupled-SpecDepth (#7)
#include "nemochonk_dual_knob_allocator.hpp"  // Wave-95 Part B: Dual-Knob Compute Allocator (AB)
#include "nemochonk_specsplice_k12.hpp"       // Wave-97: SpecSplice-K12 (K in [4..15], default OFF)
#include "nemochonk_w134_e_threeway_draft_fusion.hpp" // Wave-134-E: 3-Way Zero-VRAM Draft Fusion (default OFF)
#include "nemochonk_w143_a_vcache_grammar_drafter.hpp" // Wave-143-A: CCD0 V-Cache async grammar/suffix drafter + certified K=0 MTP (default OFF)
#include "nemochonk_w144_e_rcu_vcache_trie_and_dyn_nret.hpp" // WAVE-145-B: CCD0 EPOCH_TAGGED_RCU shared repo trie live bridge (default OFF)
#include "nemochonk_w153_e_block_verify_tool_copy_follow.hpp" // Wave-153-E: BlockVerify/ToolText/CopyFollow/Wide256 (default OFF)
#include "nemochonk_w154_b_tooltext_follow_and_sieve_live.hpp" // Wave-154-B: ToolText non-persistent fix, CrossCorpus follow(), SieveGhost live (default OFF)
#include "nemochonk_batch_cow_prefix.hpp"     // Wave-97 T4: opt-in B=2..4 Shared CoW Prefix Tree (+ WAVE-145-B guarded CoW-under-interleave FSM)
#include "nemochonk_idle_gap_scheduler.hpp"   // Wave-98 T3: opt-in preemptible tool-call idle-gap scheduler
#include "nemochonk_perf_audit.hpp"           // Wave-98 T3: silent-fallback conflict checker & audit header
#include "nemochonk_sprt_backtrack.hpp"       // Wave-99 Patch 01 (Invention AW): SPRT-Latent-Backtrack (default OFF)
#include "nemochonk_uam_tree_a3b2.hpp"        // Wave-99 Patch 01: UAM-Tree x WSS-MoE Balanced M=6 A3B2 (default OFF)
#include "nemochonk_pro7_async_vision.hpp"    // Wave-99 (Invention AX): opt-in async Pro VII W8A16 vision overlap queue
#include "nemochonk_batch_unlock_policy.hpp"  // Wave-99: opt-in B=4 HugePage + slot cap + shared-LoRA/grammar unlock
#include "nemochonk_tool_tombstone.hpp"       // Wave-100: Invention BC/BD Quad-Aligned 512 B Tool-Span-Tombstone
#include "nemochonk_apsc_hsr_blp.hpp"         // Wave-100 T2: opt-in APSC-HSR + BLP-Cert 0-FN async co-indexing
#include "nemochonk_bp1s_deferred_audit.hpp"
#include "nemochonk_bp_ctc.hpp"               // Wave-100 T2: opt-in Tri-Stage BP-CTC counterfactual </think> probe
#include "nemochonk_turn_anchor_rewind.hpp"   // Wave-101 [S2]: opt-in ReasoningRestoreCache + 8-slot pre_gen_pos rewind
#include "nemochonk_auto_route_and_memcards.hpp" // Wave-106 T11: sticky auto-LoRA router + 450-MemCards BM25 injector
#include "nemochonk_persist_early_exit.hpp"
#include "prefix_telemetry.hpp"
#include "server_helpers.hpp"
#include "session_parking.hpp"
#include "nemochonk_session_scheduler.hpp"
#include "tekken_tokenizer.hpp"
#include "think_budget.hpp"
#include "nemochonk_w136_d_conformal_think_stopper.hpp"
#include "web_ui.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <utility>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

// ============================================================================
// 0. Opt-In InfGram 4 KiB + Fixed-Share(1/T) Server Drafter Adapter (W7-15)
// ============================================================================

inline bool parse_infgram_drafter_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_INFGRAM_DRAFTER");
    if (!v || v[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

struct InfGramProposal {
    enum class Decision : uint8_t {
        Disabled = 0,
        OodSkip  = 1,
        Miss     = 2,
        Hit      = 3,
    };
    Decision decision = Decision::Disabled;
    uint32_t proposed_token = 0;
    uint16_t matched_scale = 0;
};

struct InfGramIngestStats {
    uint64_t ingested_tokens = 0;
    uint64_t total_tokens = 0;
    double update_ms = 0.0;
    uint64_t epoch = 0;
    uint16_t file_id = 0;
};

struct InfGramIngestRequest {
    bool has_text = false;
    std::string text;
    std::vector<uint32_t> token_ids;
    uint16_t file_id = 0;
    uint32_t stride = 1;
};

inline bool parse_infgram_ingest_request_json(
    const std::string& raw_body,
    InfGramIngestRequest& out,
    std::string& out_err)
{
    out = InfGramIngestRequest{};
    out_err.clear();
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(raw_body);
    } catch (const std::exception& e) {
        out_err = std::string("Invalid JSON: ") + e.what();
        return false;
    }
    if (!body.is_object()) {
        out_err = "POST /api/infgram/ingest expects a JSON object";
        return false;
    }
    if (body.contains("file_id")) {
        if (!body["file_id"].is_number_integer()) {
            out_err = "\"file_id\" must be an integer in [0, 65535]";
            return false;
        }
        const int64_t fid = body["file_id"].get<int64_t>();
        if (fid < 0 || fid > 65535) {
            out_err = "\"file_id\" must be in [0, 65535]";
            return false;
        }
        out.file_id = static_cast<uint16_t>(fid);
    }
    if (body.contains("stride")) {
        if (!body["stride"].is_number_integer()) {
            out_err = "\"stride\" must be a positive integer";
            return false;
        }
        const int64_t st = body["stride"].get<int64_t>();
        if (st < 1 || st > 64) {
            out_err = "\"stride\" must be in [1, 64]";
            return false;
        }
        out.stride = static_cast<uint32_t>(st);
    }
    const bool has_ids = body.contains("token_ids");
    const bool has_txt = body.contains("text");
    if (!has_ids && !has_txt) {
        out_err = "POST /api/infgram/ingest requires \"token_ids\" or \"text\"";
        return false;
    }
    if (has_ids) {
        if (!body["token_ids"].is_array()) {
            out_err = "\"token_ids\" must be an array of non-negative integers";
            return false;
        }
        out.token_ids.reserve(body["token_ids"].size());
        for (const auto& item : body["token_ids"]) {
            if (!item.is_number_integer()) {
                out_err = "\"token_ids\" entries must be integers";
                return false;
            }
            const int64_t tid = item.get<int64_t>();
            if (tid < 0 || tid > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                out_err = "\"token_ids\" entries must be in [0, UINT32_MAX]";
                return false;
            }
            out.token_ids.push_back(static_cast<uint32_t>(tid));
        }
        if (out.token_ids.empty()) {
            out_err = "\"token_ids\" must not be empty";
            return false;
        }
        return true;
    }
    if (!body["text"].is_string()) {
        out_err = "\"text\" must be a string";
        return false;
    }
    out.text = body["text"].get<std::string>();
    if (out.text.empty()) {
        out_err = "\"text\" must not be empty";
        return false;
    }
    out.has_text = true;
    return true;
}

inline nlohmann::json build_infgram_ingest_response_json(const InfGramIngestStats& st) {
    return {
        {"status", "ok"},
        {"ingested_tokens", st.ingested_tokens},
        {"total_tokens", st.total_tokens},
        {"update_ms", st.update_ms},
        {"epoch", st.epoch},
        {"file_id", st.file_id}
    };
}

inline nlohmann::json build_infgram_disabled_response_json() {
    return {
        {"status", "disabled"},
        {"error", "InfGram drafter disabled (set NEFON_INFGRAM_DRAFTER=1 to enable)"}
    };
}

inline void append_infgram_timings_json(
    nlohmann::json& timings,
    uint64_t queries,
    uint64_t hits,
    uint64_t ood_skips,
    double hit_rate)
{
    if (queries == 0 || !timings.is_object()) return;
    timings["infgram_queries"] = queries;
    timings["infgram_hits"] = hits;
    timings["infgram_ood_skips"] = ood_skips;
    timings["infgram_hit_rate"] = hit_rate;
}

// Bounded, RCU lock-free reader server adapter around infgram::InfGramIndex.
// When `enabled == false`, performs ZERO heap allocations and ZERO atomic ops.
class InfGramServerAdapter {
public:
    struct Config {
        size_t max_corpus_tokens = 2000000;   // bounded 2M-token corpus cap
        size_t max_file_slots = 64;           // rotating file slots for prompt/context ingest
        size_t compact_delta_tokens = 16384;  // compact RCU delta -> 4 KiB base pages beyond this
        size_t initial_bloom_keys = 32768;    // 64 KiB starter blocked Bloom filter
        size_t bloom_bytes_per_key = 2;       // 16 bits/key (~0.18% FP -> >99.8% OOD reject)
        size_t max_prompt_ingest_tokens = 16384;
    };

    explicit InfGramServerAdapter(bool enabled = false)
        : enabled_(enabled), cfg_() {}

    InfGramServerAdapter(bool enabled, Config cfg)
        : enabled_(enabled), cfg_(cfg) {}

    InfGramServerAdapter(const InfGramServerAdapter&) = delete;
    InfGramServerAdapter& operator=(const InfGramServerAdapter&) = delete;

    bool enabled() const noexcept { return enabled_; }
    const Config& config() const noexcept { return cfg_; }

    InfGramIngestStats ingest_tokens(
        const std::vector<uint32_t>& raw_tokens,
        uint16_t explicit_file_id = 0,
        uint32_t stride = 1)
    {
        InfGramIngestStats st{};
        if (!enabled_ || raw_tokens.empty()) return st;
        stride = std::max<uint32_t>(1, stride);

        std::lock_guard<std::mutex> lk(write_mu_);
        const auto t0 = std::chrono::steady_clock::now();

        const size_t max_toks = std::max<size_t>(1, cfg_.max_corpus_tokens);
        const std::vector<uint32_t>* toks_ptr = &raw_tokens;
        std::vector<uint32_t> capped;
        if (raw_tokens.size() > max_toks) {
            capped.assign(
                raw_tokens.end() - static_cast<std::ptrdiff_t>(max_toks),
                raw_tokens.end());
            toks_ptr = &capped;
        }
        const auto& toks = *toks_ptr;

        const uint16_t fid = (explicit_file_id > 0) ? explicit_file_id : allocate_auto_file_id_locked();
        bool replaced_existing = false;
        auto it_old = files_.find(fid);
        if (it_old != files_.end()) {
            replaced_existing = true;
            total_tokens_ -= it_old->second.tokens.size();
            lru_order_.erase(it_old->second.lru_it);
            it_old->second.tokens = toks;
            lru_order_.push_back(fid);
            it_old->second.lru_it = std::prev(lru_order_.end());
        } else {
            lru_order_.push_back(fid);
            files_.emplace(fid, FileEntry{toks, std::prev(lru_order_.end())});
        }
        total_tokens_ += toks.size();

        bool evicted = false;
        const size_t max_slots = std::max<size_t>(1, cfg_.max_file_slots);
        while (lru_order_.size() > max_slots || (total_tokens_ > max_toks && lru_order_.size() > 1)) {
            const uint16_t victim = lru_order_.front();
            if (victim == fid && lru_order_.size() > 1) {
                lru_order_.pop_front();
                lru_order_.push_back(fid);
                files_.at(fid).lru_it = std::prev(lru_order_.end());
                continue;
            }
            if (victim == fid) break;
            lru_order_.pop_front();
            auto vit = files_.find(victim);
            if (vit != files_.end()) {
                total_tokens_ -= vit->second.tokens.size();
                files_.erase(vit);
                evicted = true;
            }
        }

        const size_t new_keys_est = estimate_kgram_keys(toks.size(), stride);
        const bool need_compact =
            !active_index_ ||
            evicted ||
            (replaced_existing && delta_tokens_since_compact_ + toks.size() >= cfg_.compact_delta_tokens) ||
            (delta_tokens_since_compact_ + toks.size() > cfg_.compact_delta_tokens) ||
            (bloom_inserted_keys_ + new_keys_est > bloom_capacity_keys_);

        if (need_compact) {
            compact_locked();
        } else {
            // Incremental lock-free RCU LSM-Delta update: publish delta FIRST so
            // readers never observe a key in Bloom before it exists in the index.
            const auto cur_view = view_.load(std::memory_order_acquire);
            (void)active_index_->apply_delta_update(fid, toks, stride);

            auto next_bloom = std::make_shared<infgram::Prefilter8>(*cur_view->bloom);
            size_t inserted = 0;
            const size_t n = toks.size();
            for (uint32_t k : infgram::kScales) {
                if (n <= k) continue;
                for (size_t pos = k; pos < n; pos += stride) {
                    next_bloom->insert(infgram::hash_kgram(toks.data(), pos, k));
                    ++inserted;
                }
            }
            bloom_inserted_keys_ += inserted;
            delta_tokens_since_compact_ += toks.size();
            ++logical_epoch_;

            auto next_view = std::make_shared<ReadView>();
            next_view->index = active_index_;
            next_view->bloom = std::move(next_bloom);
            next_view->total_tokens = total_tokens_;
            next_view->epoch = logical_epoch_;
            view_.store(std::move(next_view), std::memory_order_release);
        }

        const auto t1 = std::chrono::steady_clock::now();
        st.ingested_tokens = static_cast<uint64_t>(toks.size());
        st.total_tokens = static_cast<uint64_t>(total_tokens_);
        st.update_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st.epoch = logical_epoch_;
        st.file_id = fid;
        return st;
    }

    InfGramIngestStats ingest_tokens_i64(
        const std::vector<int64_t>& tokens,
        uint16_t explicit_file_id = 0,
        uint32_t stride = 1,
        bool tail_cap_for_prompt = true)
    {
        if (!enabled_ || tokens.empty()) return InfGramIngestStats{};
        const size_t cap = tail_cap_for_prompt
            ? std::min(cfg_.max_prompt_ingest_tokens, cfg_.max_corpus_tokens)
            : cfg_.max_corpus_tokens;
        const size_t start = (tokens.size() > cap) ? (tokens.size() - cap) : 0;
        std::vector<uint32_t> u32;
        u32.reserve(tokens.size() - start);
        for (size_t i = start; i < tokens.size(); ++i) {
            const int64_t t = tokens[i];
            if (t >= 0 && t <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                u32.push_back(static_cast<uint32_t>(t));
            }
        }
        if (u32.size() < 5) return InfGramIngestStats{};
        return ingest_tokens(u32, explicit_file_id, stride);
    }

    void tombstone_file(uint16_t file_id) {
        if (!enabled_ || file_id == 0) return;
        std::lock_guard<std::mutex> lk(write_mu_);
        auto it = files_.find(file_id);
        if (it != files_.end()) {
            total_tokens_ -= it->second.tokens.size();
            lru_order_.erase(it->second.lru_it);
            files_.erase(it);
        }
        if (!active_index_) return;
        active_index_->tombstone_file(file_id);
        ++logical_epoch_;
        const auto cur_view = view_.load(std::memory_order_acquire);
        auto next_view = std::make_shared<ReadView>();
        next_view->index = active_index_;
        next_view->bloom = cur_view ? cur_view->bloom : std::make_shared<infgram::Prefilter8>();
        next_view->total_tokens = total_tokens_;
        next_view->epoch = logical_epoch_;
        view_.store(std::move(next_view), std::memory_order_release);
    }

    // Lock-free RCU query path: single atomic shared_ptr load, O(1) blocked Bloom
    // OOD prefilter across {32,16,8,4}, zero allocations, zero locks.
    InfGramProposal propose_next_token(const uint32_t* ctx, size_t len) const noexcept {
        InfGramProposal out{};
        if (!enabled_) return out;
        if (!ctx || len < infgram::kScales[0]) {
            out.decision = InfGramProposal::Decision::OodSkip;
            return out;
        }
        const std::shared_ptr<const ReadView> snap = view_.load(std::memory_order_acquire);
        if (!snap || !snap->index || !snap->bloom || snap->bloom->empty()) {
            out.decision = InfGramProposal::Decision::OodSkip;
            return out;
        }

        // O(1) Bloom prefilter check across all scales before touching delta map / pages.
        bool any_may_contain = false;
        for (int si = static_cast<int>(infgram::kScales.size()) - 1; si >= 0; --si) {
            const uint32_t k = infgram::kScales[static_cast<size_t>(si)];
            if (len < k) continue;
            const uint64_t h = infgram::hash_kgram(ctx, len, k);
            if (snap->bloom->may_contain(h)) {
                any_may_contain = true;
                break;
            }
        }
        if (!any_may_contain) {
            out.decision = InfGramProposal::Decision::OodSkip;
            return out;
        }

        infgram::ContinuationSlot slot{};
        if (snap->index->query_position(ctx, len, slot, nullptr, /*force_in_memory=*/true)) {
            if (slot.num_next() > 0) {
                out.decision = InfGramProposal::Decision::Hit;
                out.proposed_token = slot.next_tok[0];
                out.matched_scale = slot.scale_k;
                return out;
            }
            if (slot.draft_len > 0) {
                out.decision = InfGramProposal::Decision::Hit;
                out.proposed_token = slot.draft_tok[0];
                out.matched_scale = slot.scale_k;
                return out;
            }
        }
        out.decision = InfGramProposal::Decision::Miss;
        return out;
    }

    // Zero-allocation int64_t wrapper for NemoChonk decode history.
    InfGramProposal propose_next_token_i64(const int64_t* ctx, size_t len) const noexcept {
        InfGramProposal out{};
        if (!enabled_) return out;
        if (!ctx || len < infgram::kScales[0]) {
            out.decision = InfGramProposal::Decision::OodSkip;
            return out;
        }
        constexpr size_t kMaxK = 32;
        uint32_t tail[kMaxK];
        const size_t take = std::min(len, kMaxK);
        const size_t base = len - take;
        for (size_t i = 0; i < take; ++i) {
            const int64_t t = ctx[base + i];
            if (t < 0 || t > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                out.decision = InfGramProposal::Decision::OodSkip;
                return out;
            }
            tail[i] = static_cast<uint32_t>(t);
        }
        return propose_next_token(tail, take);
    }

    uint64_t total_tokens() const noexcept {
        if (!enabled_) return 0;
        const auto snap = view_.load(std::memory_order_acquire);
        return snap ? snap->total_tokens : 0;
    }

    uint64_t delta_epoch() const noexcept {
        if (!enabled_) return 0;
        const auto snap = view_.load(std::memory_order_acquire);
        return snap ? snap->epoch : 0;
    }

    size_t bloom_bytes() const noexcept {
        if (!enabled_) return 0;
        const auto snap = view_.load(std::memory_order_acquire);
        return (snap && snap->bloom) ? snap->bloom->bytes() : 0;
    }

    size_t num_pages() const noexcept {
        if (!enabled_) return 0;
        const auto snap = view_.load(std::memory_order_acquire);
        return (snap && snap->index) ? snap->index->num_pages() : 0;
    }

    size_t total_entries() const noexcept {
        if (!enabled_) return 0;
        const auto snap = view_.load(std::memory_order_acquire);
        return (snap && snap->index) ? static_cast<size_t>(snap->index->total_entries()) : 0;
    }

private:
    struct FileEntry {
        std::vector<uint32_t> tokens;
        std::list<uint16_t>::iterator lru_it;
    };

    struct ReadView {
        std::shared_ptr<const infgram::InfGramIndex> index;
        std::shared_ptr<const infgram::Prefilter8> bloom;
        uint64_t total_tokens = 0;
        uint64_t epoch = 0;
    };

    static size_t estimate_kgram_keys(size_t n, uint32_t stride) noexcept {
        size_t est = 0;
        for (uint32_t k : infgram::kScales) {
            if (n > k) est += (n - k + stride - 1) / stride;
        }
        return est;
    }

    uint16_t allocate_auto_file_id_locked() noexcept {
        const uint16_t cap = static_cast<uint16_t>(std::clamp<size_t>(cfg_.max_file_slots, 1, 65000));
        uint16_t fid = next_auto_file_id_;
        next_auto_file_id_ = (fid >= cap) ? 1 : static_cast<uint16_t>(fid + 1);
        return fid;
    }

    void compact_locked() {
        std::vector<std::pair<uint16_t, std::vector<uint32_t>>> all_files;
        all_files.reserve(files_.size());
        std::vector<uint64_t> all_keys;
        size_t est_keys = 0;
        for (const auto& kv : files_) {
            est_keys += estimate_kgram_keys(kv.second.tokens.size(), 1);
        }
        all_keys.reserve(est_keys);
        for (const auto& kv : files_) {
            all_files.emplace_back(kv.first, kv.second.tokens);
            const auto& toks = kv.second.tokens;
            const size_t n = toks.size();
            for (uint32_t k : infgram::kScales) {
                if (n <= k) continue;
                for (size_t pos = k; pos < n; ++pos) {
                    all_keys.push_back(infgram::hash_kgram(toks.data(), pos, k));
                }
            }
        }
        std::sort(all_keys.begin(), all_keys.end());
        all_keys.erase(std::unique(all_keys.begin(), all_keys.end()), all_keys.end());

        auto next_idx = std::make_shared<infgram::InfGramIndex>();
        infgram::InfGramIndex::BuildOptions opts;
        opts.filter_bytes_per_key = cfg_.bloom_bytes_per_key;
        opts.retain_in_memory = true;
        if (!all_files.empty()) {
            (void)next_idx->build(all_files, "", opts);
        }

        auto next_bloom = std::make_shared<infgram::Prefilter8>();
        const size_t target_cap = std::max(cfg_.initial_bloom_keys, all_keys.size() * 2);
        const size_t max_bloom_bytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB hard cap
        const size_t desired_bpk = (!all_keys.empty())
            ? std::max<size_t>(cfg_.bloom_bytes_per_key,
                               (target_cap * cfg_.bloom_bytes_per_key + all_keys.size() - 1) / all_keys.size())
            : cfg_.bloom_bytes_per_key;
        const size_t cap_bpk = (!all_keys.empty())
            ? std::max<size_t>(cfg_.bloom_bytes_per_key, max_bloom_bytes / all_keys.size())
            : cfg_.bloom_bytes_per_key;
        const size_t effective_bpk = std::min(desired_bpk, cap_bpk);
        if (!all_keys.empty()) {
            next_bloom->build(all_keys, effective_bpk);
        }

        active_index_ = std::move(next_idx);
        bloom_inserted_keys_ = all_keys.size();
        bloom_capacity_keys_ = (!all_keys.empty())
            ? std::max(all_keys.size(), next_bloom->bytes() / std::max<size_t>(1, cfg_.bloom_bytes_per_key))
            : 0;
        delta_tokens_since_compact_ = 0;
        ++logical_epoch_;

        auto next_view = std::make_shared<ReadView>();
        next_view->index = active_index_;
        next_view->bloom = std::move(next_bloom);
        next_view->total_tokens = total_tokens_;
        next_view->epoch = logical_epoch_;
        view_.store(std::move(next_view), std::memory_order_release);
    }

    const bool enabled_ = false;
    Config cfg_{};

    // Writers serialize on write_mu_; readers load view_ atomically (zero locks).
    std::mutex write_mu_;
    std::list<uint16_t> lru_order_;
    std::unordered_map<uint16_t, FileEntry> files_;
    std::shared_ptr<infgram::InfGramIndex> active_index_;
    size_t total_tokens_ = 0;
    size_t delta_tokens_since_compact_ = 0;
    size_t bloom_inserted_keys_ = 0;
    size_t bloom_capacity_keys_ = 0;
    uint16_t next_auto_file_id_ = 1;
    uint64_t logical_epoch_ = 0;

    std::atomic<std::shared_ptr<const ReadView>> view_{};
};

// Lightweight per-request shadow/proposal telemetry tracker (Contract B Fixed-Share(1/T)).
// Zero heap allocations; only invoked when InfGramServerAdapter::enabled() is true.
struct InfGramRequestShadow {
    uint64_t queries = 0;
    uint64_t hits = 0;
    uint64_t ood_skips = 0;
    InfGramProposal::Decision pending_decision = InfGramProposal::Decision::Disabled;
    uint32_t pending_tok = 0;
    bool has_pending = false;
    infgram::FixedShareMixer mixer{2, 4096.0, true};

    void prepare_next(const InfGramServerAdapter& adapter, const int64_t* history, size_t len) noexcept {
        if (len < infgram::kScales[0]) {
            has_pending = false;
            return;
        }
        const InfGramProposal p = adapter.propose_next_token_i64(history, len);
        pending_decision = p.decision;
        pending_tok = p.proposed_token;
        has_pending = (p.decision != InfGramProposal::Decision::Disabled);
    }

    void verify_actual(int64_t actual_tok) noexcept {
        if (!has_pending) return;
        has_pending = false;
        ++queries;
        if (pending_decision == InfGramProposal::Decision::OodSkip) {
            ++ood_skips;
            const double probs[2] = {0.5, 0.5};
            (void)mixer.observe_token(0, probs);
        } else if (pending_decision == InfGramProposal::Decision::Hit) {
            const bool matched =
                (actual_tok >= 0 &&
                 actual_tok <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
                 static_cast<uint32_t>(actual_tok) == pending_tok);
            if (matched) ++hits;
            const double probs[2] = {0.5, matched ? 0.9 : 0.05};
            (void)mixer.observe_token(0, probs);
        } else {
            const double probs[2] = {0.5, 0.25};
            (void)mixer.observe_token(0, probs);
        }
    }

    double hit_rate() const noexcept {
        return (queries > 0) ? (static_cast<double>(hits) / static_cast<double>(queries)) : 0.0;
    }
};

#ifndef NEFON_INFGRAM_ADAPTER_ONLY

// ============================================================================
// 1. Anthropic cache_control: ephemeral & Usage Helpers (Pi, Claude Code, Cline, OpenCode)
// ============================================================================

struct AnthropicCacheControlInfo {
    bool has_any = false;
    bool top_level_marked = false;
    bool system_marked = false;
    bool tools_marked = false;
    std::vector<int> message_indices; // indices into rendered OpenAI-style messages array
};

inline AnthropicCacheControlInfo extract_anthropic_cache_control(
    const nlohmann::json& body,
    const std::vector<int>& converted_msg_breaks = {})
{
    AnthropicCacheControlInfo info;
    if (!body.is_object()) return info;

    if (block_wants_cache(body)) {
        info.top_level_marked = true;
        info.has_any = true;
    }

    if (body.contains("system")) {
        const auto& sys = body["system"];
        if (sys.is_array()) {
            for (const auto& blk : sys) {
                if (block_wants_cache(blk)) {
                    info.system_marked = true;
                    info.has_any = true;
                    break;
                }
            }
        }
    }

    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (block_wants_cache(t)) {
                info.tools_marked = true;
                info.has_any = true;
                break;
            }
            if (t.is_object() && t.contains("function") && block_wants_cache(t["function"])) {
                info.tools_marked = true;
                info.has_any = true;
                break;
            }
        }
    }

    info.message_indices = converted_msg_breaks;
    if (converted_msg_breaks.empty() && body.contains("messages") && body["messages"].is_array()) {
        // Also support OpenAI-style messages where clients (e.g. Pi / Cline) attach cache_control
        // to message objects or content array blocks.
        int idx = 0;
        for (const auto& m : body["messages"]) {
            bool marked = block_wants_cache(m);
            if (!marked && m.is_object() && m.contains("content") && m["content"].is_array()) {
                for (const auto& blk : m["content"]) {
                    if (block_wants_cache(blk)) {
                        marked = true;
                        break;
                    }
                }
            }
            if (marked) {
                info.message_indices.push_back(idx);
                if (m.is_object() && m.value("role", "") == "system") {
                    info.system_marked = true;
                }
            }
            ++idx;
        }
    }
    if (!info.message_indices.empty()) {
        std::sort(info.message_indices.begin(), info.message_indices.end());
        info.message_indices.erase(
            std::unique(info.message_indices.begin(), info.message_indices.end()),
            info.message_indices.end());
        info.has_any = true;
    }
    return info;
}

inline std::vector<int> resolve_cache_control_offsets(
    const AnthropicCacheControlInfo& info,
    const std::vector<int>& msg_end_tokens,
    int tools_end_token,
    int prompt_tokens)
{
    std::vector<int> offsets;
    if (!info.has_any || prompt_tokens <= 0) return offsets;

    for (int mi : info.message_indices) {
        if (mi >= 0 && mi < static_cast<int>(msg_end_tokens.size())) {
            const int off = std::min(msg_end_tokens[static_cast<size_t>(mi)], prompt_tokens);
            if (off > 0) offsets.push_back(off);
        }
    }
    if (info.tools_marked && tools_end_token > 0) {
        offsets.push_back(std::min(tools_end_token, prompt_tokens));
    }
    if (info.top_level_marked) {
        offsets.push_back(prompt_tokens);
    }
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    return offsets;
}

struct AnthropicUsage {
    size_t input_tokens = 0;
    size_t cache_creation_input_tokens = 0;
    size_t cache_read_input_tokens = 0;
    size_t output_tokens = 0;

    nlohmann::json to_json() const {
        return {
            {"input_tokens", input_tokens},
            {"cache_creation_input_tokens", cache_creation_input_tokens},
            {"cache_read_input_tokens", cache_read_input_tokens},
            {"output_tokens", output_tokens}
        };
    }
};

// Official Anthropic Messages API usage breakdown:
//   prompt_tokens == input_tokens + cache_creation_input_tokens + cache_read_input_tokens
//   - cache_read_input_tokens     = prefix_hit_tokens (restored from PrefixRing / live KV)
//   - cache_creation_input_tokens = newly prefilled tokens up to the furthest cache_control
//                                   breakpoint (when cache_control is active & prefix cache enabled)
//   - input_tokens                = remaining uncached prompt tokens
inline AnthropicUsage compute_anthropic_usage(
    size_t prompt_tokens,
    size_t prefix_hit_tokens,
    size_t output_tokens,
    bool has_cache_control,
    size_t max_cache_breakpoint_tokens,
    bool prefix_cache_enabled) noexcept
{
    AnthropicUsage u;
    u.output_tokens = output_tokens;
    const size_t read_toks = std::min(prefix_hit_tokens, prompt_tokens);
    u.cache_read_input_tokens = read_toks;
    if (has_cache_control && prefix_cache_enabled) {
        const size_t bp = (max_cache_breakpoint_tokens > 0)
            ? std::min(max_cache_breakpoint_tokens, prompt_tokens)
            : prompt_tokens;
        if (bp > read_toks) {
            u.cache_creation_input_tokens = bp - read_toks;
        }
    }
    const size_t accounted = u.cache_read_input_tokens + u.cache_creation_input_tokens;
    u.input_tokens = (prompt_tokens > accounted) ? (prompt_tokens - accounted) : 0;
    return u;
}

// ============================================================================
// 2. Interactive 3-Level Priority Queue + /api/warm Format Detection
// ============================================================================

enum class RequestPriority : int {
    High       = 0, // "high" | "interactive" | "urgent"
    Normal     = 1, // "normal" | "default"
    Background = 2, // "background" | "batch" | "low" | "warm"
};

inline const char* request_priority_name(RequestPriority p) noexcept {
    switch (p) {
        case RequestPriority::High:       return "high";
        case RequestPriority::Normal:     return "normal";
        case RequestPriority::Background: return "background";
    }
    return "normal";
}

inline bool parse_priority_string(std::string s, RequestPriority& out) noexcept {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    s = s.substr(b, e - b);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "high" || s == "interactive" || s == "urgent") {
        out = RequestPriority::High;
        return true;
    }
    if (s == "normal" || s == "default") {
        out = RequestPriority::Normal;
        return true;
    }
    if (s == "background" || s == "batch" || s == "low" || s == "warm") {
        out = RequestPriority::Background;
        return true;
    }
    return false;
}

inline RequestPriority parse_request_priority(
    const std::string& header_value,
    const nlohmann::json& body,
    RequestPriority default_prio = RequestPriority::Normal) noexcept
{
    RequestPriority parsed = default_prio;
    if (!header_value.empty() && parse_priority_string(header_value, parsed)) {
        return parsed;
    }
    if (body.is_object() && body.contains("priority") && body["priority"].is_string()) {
        if (parse_priority_string(body["priority"].get<std::string>(), parsed)) {
            return parsed;
        }
    }
    return default_prio;
}

inline RequestPriority parse_request_priority_headers(
    const std::string& megaslot_header_value,
    const std::string& nefon_header_value,
    const nlohmann::json& body,
    RequestPriority default_prio = RequestPriority::Normal) noexcept
{
    RequestPriority parsed = default_prio;
    if (!megaslot_header_value.empty() && parse_priority_string(megaslot_header_value, parsed)) {
        return parsed;
    }
    if (!nefon_header_value.empty() && parse_priority_string(nefon_header_value, parsed)) {
        return parsed;
    }
    if (body.is_object() && body.contains("priority") && body["priority"].is_string()) {
        if (parse_priority_string(body["priority"].get<std::string>(), parsed)) {
            return parsed;
        }
    }
    return default_prio;
}

struct CachedVramSnapshot {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    size_t used_bytes = 0;
};

inline CachedVramSnapshot decode_cached_vram(size_t free_bytes, size_t total_bytes) noexcept {
    CachedVramSnapshot snap;
    snap.total_bytes = total_bytes;
    snap.free_bytes = (free_bytes <= total_bytes) ? free_bytes : total_bytes;
    snap.used_bytes = (total_bytes >= snap.free_bytes) ? (total_bytes - snap.free_bytes) : 0;
    return snap;
}

struct SseStateKey {
    bool busy = false;
    uint64_t active_turn_seq = 0;
    int phase = 0; // 0=idle, 1=prefill, 2=decode

    bool operator==(const SseStateKey& o) const noexcept {
        return busy == o.busy && active_turn_seq == o.active_turn_seq && phase == o.phase;
    }
    bool operator!=(const SseStateKey& o) const noexcept { return !(*this == o); }
};

// Coalesces high-frequency SSE snapshot notifications to at most 1 frame per `min_interval`
// (default 100 ms / 10 Hz) during steady-state generation, while flushing immediately on
// phase changes, turn start/completion, and idle wakeups after cooldown.
class SseFrameCoalescer {
public:
    using Clock = std::chrono::steady_clock;

    explicit SseFrameCoalescer(std::chrono::milliseconds min_interval = std::chrono::milliseconds(100)) noexcept
        : min_interval_(min_interval) {}

    void mark_emitted(Clock::time_point now, const SseStateKey& state) noexcept {
        has_emitted_ = true;
        pending_dirty_ = false;
        last_emit_ = now;
        last_state_ = state;
    }

    bool should_emit(Clock::time_point now, const SseStateKey& state, bool has_new_version) noexcept {
        if (!has_emitted_) {
            return true;
        }
        if (state != last_state_) {
            return true;
        }
        if (!has_new_version && !pending_dirty_) {
            return false;
        }
        if ((now - last_emit_) >= min_interval_) {
            return true;
        }
        pending_dirty_ = true;
        return false;
    }

    std::chrono::milliseconds next_wait(
        Clock::time_point now,
        std::chrono::milliseconds idle_timeout = std::chrono::milliseconds(250)) const noexcept {
        if (!pending_dirty_ || !has_emitted_) {
            return idle_timeout;
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_emit_);
        if (elapsed >= min_interval_) {
            return std::chrono::milliseconds(1);
        }
        const auto rem = min_interval_ - elapsed;
        return (rem < idle_timeout) ? std::max(std::chrono::milliseconds(1), rem) : idle_timeout;
    }

    bool pending_dirty() const noexcept { return pending_dirty_; }

private:
    std::chrono::milliseconds min_interval_;
    bool has_emitted_ = false;
    bool pending_dirty_ = false;
    Clock::time_point last_emit_{};
    SseStateKey last_state_{};
};

// Deadlock-free 3-level priority turn gate (High > Normal > Background) with:
//   - strict FIFO ordering within the same priority level,
//   - bounded anti-starvation promotion with fair alternation across Normal & Background,
//   - time-based aging so Background waiters aged >= `bg_aging_timeout` are always promoted,
//   - safe preemptible Background generation (entering High/Normal signals the active
//     Background holder's atomic cancel flag; cleared safely on release before return),
//   - clean cancellation if a queued client disconnects before receiving its slot.
struct PriorityTurnGateQueueMeta {
    uint64_t req_id = 0;
    std::string session_id;
    std::string client;
    std::string effort;
    size_t prompt_tokens = 0;
    bool solo = false; // Wave-131-B: mark the solo generation waiter for starvation accounting
};

class PriorityTurnGate {
public:
    struct QueueCounts {
        size_t high = 0;
        size_t normal = 0;
        size_t background = 0;
        size_t total() const noexcept { return high + normal + background; }
    };

    using QueueMeta = PriorityTurnGateQueueMeta;

    struct QueuePolicy {
        bool prefill_srpt = true;
        int srpt_aging_ms = 2000;
    };

    class Lease {
    public:
        Lease() = default;
        explicit Lease(PriorityTurnGate* g) noexcept : gate_(g) {}
        ~Lease() { release(); }

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : gate_(o.gate_) { o.gate_ = nullptr; }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                release();
                gate_ = o.gate_;
                o.gate_ = nullptr;
            }
            return *this;
        }

        bool acquired() const noexcept { return gate_ != nullptr; }
        explicit operator bool() const noexcept { return acquired(); }

        void release() {
            if (gate_) {
                PriorityTurnGate* g = gate_;
                gate_ = nullptr;
                g->release_slot();
            }
        }

    private:
        PriorityTurnGate* gate_ = nullptr;
    };

    static bool prefill_srpt_env_enabled() noexcept {
        const char* v = hf::env::get("NEFON_NO_PREFILL_SRPT");
        if (!v || v[0] == '\0') return true;
        return !(std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                 std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0);
    }

    static int srpt_aging_env_ms() noexcept { // 0 disables SRPT (everything counts as aged)
        const char* v = hf::env::get("NEFON_SRPT_AGING_MS");
        if (!v || v[0] == '\0') return 2000;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || parsed < 0) return 2000;
        return static_cast<int>(std::min<long>(parsed, 600000));
    }

    explicit PriorityTurnGate(
        int anti_starvation_limit = 4,
        std::chrono::milliseconds bg_aging_timeout = std::chrono::milliseconds(60000),
        int srpt_override = -1,
        std::chrono::milliseconds srpt_aging_timeout = std::chrono::milliseconds(-1)) noexcept
        : anti_starvation_limit_(std::max(0, anti_starvation_limit)),
          bg_aging_timeout_(bg_aging_timeout),
          srpt_enabled_(srpt_override < 0 ? prefill_srpt_env_enabled() : (srpt_override > 0)),
          srpt_aging_ms_(srpt_aging_timeout.count() >= 0
                             ? srpt_aging_timeout
                             : std::chrono::milliseconds(srpt_aging_env_ms())) {}

    QueuePolicy srpt_policy() const noexcept {
        return {srpt_enabled_, static_cast<int>(srpt_aging_ms_.count())};
    }

    // `preempt_flag` MUST outlive the returned Lease (guaranteed when declared before Lease).
    Lease acquire(RequestPriority prio,
                  const std::function<bool()>& cancel_check = nullptr,
                  int poll_ms = 25,
                  bool allow_after_stop = false,
                  std::atomic<bool>* preempt_flag = nullptr,
                  uint32_t work_hint = 0,
                  QueueMeta queue_meta = {})
    {
        return acquire_impl(prio, cancel_check, /*has_timeout=*/false, 0, poll_ms, allow_after_stop, preempt_flag, work_hint, std::move(queue_meta));
    }

    Lease acquire_for(RequestPriority prio,
                      const std::function<bool()>& cancel_check,
                      int timeout_ms,
                      int poll_ms = 25,
                      bool allow_after_stop = false,
                      std::atomic<bool>* preempt_flag = nullptr,
                      uint32_t work_hint = 0,
                      QueueMeta queue_meta = {})
    {
        return acquire_impl(prio, cancel_check, /*has_timeout=*/true, std::max(0, timeout_ms), poll_ms, allow_after_stop, preempt_flag, work_hint, std::move(queue_meta));
    }

    void notify_stop() {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_requested_ = true;
        cv_.notify_all();
    }

    QueueCounts queue_counts() const {
        std::lock_guard<std::mutex> lk(mtx_);
        QueueCounts c;
        for (const Waiter* w : waiters_) {
            if (w->prio == RequestPriority::High) ++c.high;
            else if (w->prio == RequestPriority::Normal) ++c.normal;
            else ++c.background;
        }
        return c;
    }

    // Oldest currently waiting solo generation (0 when none); used by Wave-131-B admission backpressure.
    int64_t oldest_solo_wait_ms() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        const auto now = std::chrono::steady_clock::now();
        int64_t oldest = 0;
        for (const Waiter* w : waiters_) {
            if (!w->meta.solo || w->granted) continue;
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - w->enqueued_at).count();
            oldest = std::max(oldest, static_cast<int64_t>(ms));
        }
        return oldest;
    }

    std::vector<LiveSessionMonitor::QueuedRequestInfo> queued_snapshot() const {
        const auto now = std::chrono::steady_clock::now();
        std::vector<LiveSessionMonitor::QueuedRequestInfo> out;
        std::vector<const Waiter*> sorted;
        std::lock_guard<std::mutex> lk(mtx_);
        sorted.reserve(waiters_.size());
        for (const Waiter* w : waiters_) sorted.push_back(w);
        std::sort(sorted.begin(), sorted.end(), [](const Waiter* a, const Waiter* b) {
            if (a->prio != b->prio) return static_cast<int>(a->prio) < static_cast<int>(b->prio);
            return a->seq < b->seq;
        });
        out.reserve(sorted.size());
        for (size_t i = 0; i < sorted.size(); ++i) {
            const Waiter* w = sorted[i];
            LiveSessionMonitor::QueuedRequestInfo qi;
            qi.req_id = w->meta.req_id;
            qi.session_id = w->meta.session_id;
            qi.client = w->meta.client;
            qi.effort = w->meta.effort;
            qi.queue_position = i + 1;
            qi.waiting_s = std::max(0.0, std::chrono::duration<double>(now - w->enqueued_at).count());
            qi.prompt_tokens = w->meta.prompt_tokens;
            out.push_back(std::move(qi));
        }
        return out;
    }

private:
    Lease acquire_impl(RequestPriority prio,
                       const std::function<bool()>& cancel_check,
                       bool has_timeout,
                       int timeout_ms,
                       int poll_ms,
                       bool allow_after_stop,
                       std::atomic<bool>* preempt_flag,
                       uint32_t work_hint,
                       QueueMeta queue_meta)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock<std::mutex> lk(mtx_);
        // W106 T12: invoke cancel_check() WITHOUT holding mtx_ so SSE queue keepalive
        // writes (": queued\n\n") never stall release_slot() or queue introspection.
        auto poll_cancel_unlocked = [&]() -> bool {
            if (!allow_after_stop && stop_requested_) return true;
            if (!cancel_check) return false;
            lk.unlock();
            bool cancelled = false;
            try {
                cancelled = cancel_check();
            } catch (...) {
                lk.lock();
                throw;
            }
            lk.lock();
            return cancelled || (!allow_after_stop && stop_requested_);
        };
        if (poll_cancel_unlocked()) return Lease{};

        if (!occupied_ && waiters_.empty()) {
            occupied_ = true;
            holder_prio_ = prio;
            holder_preempt_flag_ = (prio == RequestPriority::Background) ? preempt_flag : nullptr;
            high_streak_ = 0;
            normal_streak_ = 0;
            return Lease(this);
        }

        if (has_timeout && timeout_ms <= 0) {
            return Lease{};
        }

        // Preempt active Background generation cleanly when High or Normal arrives.
        if (occupied_ && prio != RequestPriority::Background &&
            holder_prio_ == RequestPriority::Background && holder_preempt_flag_ != nullptr) {
            holder_preempt_flag_->store(true, std::memory_order_release);
        }

        Waiter w;
        w.seq = ++next_seq_;
        w.prio = prio;
        w.preempt_flag = (prio == RequestPriority::Background) ? preempt_flag : nullptr;
        w.enqueued_at = std::chrono::steady_clock::now();
        w.work_hint = work_hint;          // Astra #11: assigned before the waiter is published under mtx_
        w.meta = std::move(queue_meta);
        w.granted = false;
        waiters_.push_back(&w);

        struct WaiterCleanup {
            PriorityTurnGate* self;
            std::unique_lock<std::mutex>& lk;
            Waiter& w;
            bool active = true;
            ~WaiterCleanup() noexcept {
                if (!active) return;
                if (!lk.owns_lock()) lk.lock();
                if (w.granted) self->release_slot_locked();
                else self->erase_waiter_locked(&w);
            }
        } waiter_cleanup{this, lk, w, true};

        while (!w.granted) {
            if (poll_cancel_unlocked()) {
                return Lease{};
            }
            if (w.granted) {
                break;
            }
            if (has_timeout) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    return Lease{};
                }
                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
                const auto wait_dur = cancel_check
                    ? std::min(rem, std::chrono::milliseconds(std::max(1, poll_ms)))
                    : rem;
                const auto capped_wait = (wait_dur.count() <= 0) ? std::chrono::milliseconds(1) : wait_dur;
                cv_.wait_for(lk, capped_wait, [&] {
                    return w.granted || (!allow_after_stop && stop_requested_);
                });
                if (!w.granted && std::chrono::steady_clock::now() >= deadline) {
                    return Lease{};
                }
            } else if (cancel_check) {
                cv_.wait_for(lk, std::chrono::milliseconds(std::max(1, poll_ms)), [&] {
                    return w.granted || (!allow_after_stop && stop_requested_);
                });
            } else {
                cv_.wait(lk, [&] {
                    return w.granted || (!allow_after_stop && stop_requested_);
                });
            }
        }

        if (poll_cancel_unlocked()) {
            return Lease{};
        }
        waiter_cleanup.active = false;
        return Lease(this);
    }

    struct Waiter {
        uint64_t seq = 0;
        RequestPriority prio = RequestPriority::Normal;
        std::atomic<bool>* preempt_flag = nullptr;
        std::chrono::steady_clock::time_point enqueued_at{};
        bool granted = false;
        uint32_t work_hint = 0; // remaining prefill tokens; 0 = unknown -> FIFO
        QueueMeta meta;
    };

    void erase_waiter_locked(Waiter* target) {
        auto it = std::find(waiters_.begin(), waiters_.end(), target);
        if (it != waiters_.end()) waiters_.erase(it);
    }

    // Caller holds mtx_. Aged waiters first (FIFO), then SRPT when every hint in the tier is known, else FIFO.
    Waiter* pick_tier_locked(int tier, const std::chrono::steady_clock::time_point& now) const {
        Waiter* aged = nullptr;
        Waiter* shortest = nullptr;
        Waiter* oldest = nullptr;
        bool all_known = true;
        for (Waiter* w : waiters_) {
            if (static_cast<int>(w->prio) != tier) continue;
            if (!oldest || w->seq < oldest->seq) oldest = w;
            if (w->work_hint == 0) {
                all_known = false;
            } else if (!shortest || w->work_hint < shortest->work_hint ||
                       (w->work_hint == shortest->work_hint && w->seq < shortest->seq)) {
                shortest = w;
            }
            if (srpt_enabled_ && now - w->enqueued_at >= srpt_aging_ms_ &&
                (!aged || w->seq < aged->seq)) {
                aged = w;
            }
        }
        if (aged) return aged;
        return (srpt_enabled_ && all_known && shortest) ? shortest : oldest;
    }

    void release_slot() {
        std::lock_guard<std::mutex> lk(mtx_);
        release_slot_locked();
    }

    void release_slot_locked() {
        // Always clear holder preemption pointer before the previous holder's Lease returns.
        holder_preempt_flag_ = nullptr;

        if (waiters_.empty()) {
            occupied_ = false;
            holder_prio_ = RequestPriority::Normal;
            high_streak_ = 0;
            normal_streak_ = 0;
            last_promoted_bg_ = false;
            cv_.notify_all();
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        Waiter* best[3] = {
            pick_tier_locked(0, now), pick_tier_locked(1, now), pick_tier_locked(2, now)};

        // Astra #11: Background promotion is independent of SRPT — the OLDEST waiter that exceeded
        // bg_aging_timeout_ is promoted even when a younger short Background waiter wins the SRPT pick.
        Waiter* bg_overdue = nullptr;
        if (bg_aging_timeout_.count() > 0) {
            for (Waiter* w : waiters_) {
                if (w->prio != RequestPriority::Background) continue;
                if ((now - w->enqueued_at) < bg_aging_timeout_) continue;
                if (!bg_overdue || w->seq < bg_overdue->seq) bg_overdue = w;
            }
        }

        Waiter* chosen = nullptr;
        const bool bg_aged = (bg_overdue != nullptr);
        const bool lower_than_high = (best[1] != nullptr || best[2] != nullptr);
        const bool lower_than_normal = (best[2] != nullptr);

        if (bg_aged) {
            // Time-based aging guarantees Background never starves under continuous High+Normal traffic.
            chosen = bg_overdue;
            high_streak_ = 0;
            normal_streak_ = 0;
            last_promoted_bg_ = true;
        } else if (best[0] != nullptr) {
            if (anti_starvation_limit_ > 0 && lower_than_high && high_streak_ >= anti_starvation_limit_) {
                if (best[1] != nullptr && best[2] != nullptr) {
                    // Fair alternation across waiting lower tiers (fixes Background starvation!).
                    chosen = last_promoted_bg_ ? best[1] : best[2];
                    last_promoted_bg_ = (chosen == best[2]);
                } else {
                    chosen = best[1] ? best[1] : best[2];
                    last_promoted_bg_ = (chosen == best[2]);
                }
                high_streak_ = 0;
                if (chosen == best[1]) {
                    normal_streak_ = lower_than_normal ? (normal_streak_ + 1) : 0;
                } else {
                    normal_streak_ = 0;
                }
            } else {
                chosen = best[0];
                high_streak_ = lower_than_high ? (high_streak_ + 1) : 0;
            }
        } else if (best[1] != nullptr) {
            high_streak_ = 0;
            if (anti_starvation_limit_ > 0 && lower_than_normal && normal_streak_ >= anti_starvation_limit_) {
                chosen = best[2];
                normal_streak_ = 0;
                last_promoted_bg_ = true;
            } else {
                chosen = best[1];
                normal_streak_ = lower_than_normal ? (normal_streak_ + 1) : 0;
            }
        } else {
            chosen = best[2];
            high_streak_ = 0;
            normal_streak_ = 0;
            last_promoted_bg_ = true;
        }

        erase_waiter_locked(chosen);
        chosen->granted = true;
        occupied_ = true;
        holder_prio_ = chosen->prio;
        holder_preempt_flag_ = (chosen->prio == RequestPriority::Background) ? chosen->preempt_flag : nullptr;
        cv_.notify_all();
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    bool occupied_ = false;
    bool stop_requested_ = false;
    RequestPriority holder_prio_ = RequestPriority::Normal;
    std::atomic<bool>* holder_preempt_flag_ = nullptr;
    uint64_t next_seq_ = 0;
    int high_streak_ = 0;
    int normal_streak_ = 0;
    bool last_promoted_bg_ = false;
    int anti_starvation_limit_ = 4;
    std::chrono::milliseconds bg_aging_timeout_{60000};
    bool srpt_enabled_ = true;
    std::chrono::milliseconds srpt_aging_ms_{2000};
    std::vector<Waiter*> waiters_;
};

// W106 T12: Emits ": queued\n\n" SSE comments while a stream=true request waits for the
// active turn lock/slot or prefill completion, preventing Node/Undici UND_ERR_BODY_TIMEOUT
// (300s). Also aborts immediately when the client disconnects (is_writable()==false or write fails).
struct SseQueueKeepAlive {
    static constexpr const char kFrame[] = ": queued\n\n";
    static constexpr size_t kFrameLen = sizeof(kFrame) - 1;

    int64_t interval_ms = 15000;
    int64_t last_emit_ms = 0;
    uint64_t sent_count = 0;
    bool enabled = true;
    bool active = true;

    SseQueueKeepAlive(int64_t now_ms, int64_t interval_ms_in = 15000, bool enabled_in = true) noexcept
        : interval_ms(interval_ms_in),
          last_emit_ms(now_ms),
          enabled(enabled_in && interval_ms_in > 0) {}

    void mark_started() noexcept { active = false; }
    void mark_emitted(int64_t now_ms) noexcept { last_emit_ms = now_ms; }

    // Returns true if the waiting client is still writable (even if no keepalive was due);
    // returns false if disconnected or the keepalive write failed.
    template <typename WritableFn, typename WriteFn>
    bool poll(int64_t now_ms, WritableFn&& is_writable, WriteFn&& write_fn) {
        if (!is_writable()) return false;
        if (!enabled || !active || interval_ms <= 0) return true;
        if (now_ms - last_emit_ms < interval_ms) return true;
        if (!write_fn(kFrame, kFrameLen)) return false;
        last_emit_ms = now_ms;
        ++sent_count;
        return true;
    }
};

enum class WarmRequestFormat : uint8_t {
    OpenAI    = 0,
    Anthropic = 1,
    RawPrompt = 2,
};

inline WarmRequestFormat detect_warm_request_format(const nlohmann::json& body) {
    if (!body.is_object()) {
        throw std::runtime_error("POST /api/warm expects a JSON object");
    }
    if (body.contains("prompt") && body["prompt"].is_string()) {
        return WarmRequestFormat::RawPrompt;
    }
    if (!body.contains("messages") || !body["messages"].is_array()) {
        throw std::runtime_error("POST /api/warm requires \"messages\" or \"prompt\"");
    }
    if (body.contains("format") && body["format"].is_string()) {
        const std::string fmt = body["format"].get<std::string>();
        if (fmt == "anthropic") return WarmRequestFormat::Anthropic;
        if (fmt == "openai")    return WarmRequestFormat::OpenAI;
    }
    if (body.contains("system")) {
        return WarmRequestFormat::Anthropic;
    }
    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (t.is_object() && t.contains("input_schema")) {
                return WarmRequestFormat::Anthropic;
            }
        }
    }
    for (const auto& m : body["messages"]) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& blk : m["content"]) {
            if (!blk.is_object()) continue;
            const std::string bt = blk.value("type", "");
            if (bt == "tool_use" || bt == "tool_result" || bt == "thinking") {
                return WarmRequestFormat::Anthropic;
            }
        }
    }
    return WarmRequestFormat::OpenAI;
}

// ============================================================================
// 2b. HTTP Security Helpers (Host rebinding guard, same-origin CORS, API key exemption, pool sizing)
// ============================================================================

inline size_t parse_http_thread_count() {
    const char* v = hf::env::get("NEFON_HTTP_THREADS");
    if (!v || v[0] == '\0') return 32;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || n <= 0) return 32;
    return static_cast<size_t>(std::clamp<long>(n, 1, 256));
}

inline bool is_api_key_exempt_path(std::string_view path) noexcept {
    return path == "/health" || path == "/" || path == "/ui";
}

struct HostOriginPolicy {
    std::vector<std::string> allowed_hosts;   // lowercase hostnames without port (IPv6 bracketed or bare)
    std::vector<std::string> allowed_origins; // lowercase exact origin URLs
    bool wildcard_bind = false;               // true when binding 0.0.0.0, ::, [::], or empty
    bool allow_any_origin = false;            // explicit rollback switch: MEGASLOT_ALLOW_ANY_ORIGIN=1

    static std::string to_lower_trim(std::string_view sv) {
        size_t b = 0;
        while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
        size_t e = sv.size();
        while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
        std::string out(sv.substr(b, e - b));
        for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::vector<std::string> split_csv_lower(const char* raw) {
        std::vector<std::string> out;
        if (!raw || raw[0] == '\0') return out;
        std::string_view sv(raw);
        while (!sv.empty()) {
            const size_t comma = sv.find(',');
            const std::string_view tok = (comma == std::string_view::npos) ? sv : sv.substr(0, comma);
            std::string item = to_lower_trim(tok);
            while (!item.empty() && item.back() == '/') item.pop_back();
            if (!item.empty()) out.push_back(std::move(item));
            if (comma == std::string_view::npos) break;
            sv.remove_prefix(comma + 1);
        }
        return out;
    }

    static bool is_valid_port(std::string_view port) noexcept {
        if (port.empty() || port.size() > 5) return false;
        unsigned long val = 0;
        for (char c : port) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            val = val * 10ul + static_cast<unsigned long>(c - '0');
        }
        return val >= 1ul && val <= 65535ul;
    }

    // Strict parser for HTTP Host / Origin authority (`host` or `host:port`, `[ipv6]` or `[ipv6]:port`).
    static bool parse_authority(std::string_view raw, std::string& out_host_lc, std::string& out_port) {
        out_host_lc.clear();
        out_port.clear();
        std::string s = to_lower_trim(raw);
        if (s.empty() || s.find('/') != std::string::npos ||
            s.find('@') != std::string::npos ||
            s.find('?') != std::string::npos ||
            s.find('#') != std::string::npos ||
            s.find(' ') != std::string::npos ||
            s.find('\t') != std::string::npos) {
            return false;
        }
        if (s.front() == '[') {
            const size_t rb = s.find(']');
            if (rb == std::string::npos) return false;
            out_host_lc = s.substr(0, rb + 1);
            const std::string_view tail = std::string_view(s).substr(rb + 1);
            if (tail.empty()) return true;
            if (tail.front() != ':') return false;
            const std::string_view port = tail.substr(1);
            if (!is_valid_port(port)) return false;
            out_port.assign(port);
            return true;
        }
        const size_t colon = s.find(':');
        if (colon == std::string::npos) {
            out_host_lc = std::move(s);
            return !out_host_lc.empty();
        }
        if (s.find(':', colon + 1) != std::string::npos) {
            // Bare IPv6 (e.g. "::1" when passed as bind_host without brackets); no port allowed.
            out_host_lc = std::move(s);
            return true;
        }
        out_host_lc = s.substr(0, colon);
        const std::string_view port = std::string_view(s).substr(colon + 1);
        if (out_host_lc.empty() || !is_valid_port(port)) return false;
        out_port.assign(port);
        return true;
    }

    static bool is_valid_ipv4(std::string_view s) noexcept {
        int octets = 0;
        size_t i = 0;
        while (i < s.size()) {
            if (octets == 4) return false;
            const size_t dot = s.find('.', i);
            const std::string_view part = (dot == std::string_view::npos) ? s.substr(i) : s.substr(i, dot - i);
            if (part.empty() || part.size() > 3) return false;
            if (part.size() > 1 && part.front() == '0') return false;
            int val = 0;
            for (char c : part) {
                if (!std::isdigit(static_cast<unsigned char>(c))) return false;
                val = val * 10 + (c - '0');
            }
            if (val > 255) return false;
            ++octets;
            if (dot == std::string_view::npos) break;
            i = dot + 1;
            if (i == s.size()) return false; // trailing dot
        }
        return octets == 4;
    }

    static bool is_hex_digit(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static bool is_valid_ipv6_inner(std::string_view inner) noexcept {
        if (inner.size() < 2) return false;
        // Optional RFC 6874 zone ID (%25<zone> or %<zone>).
        if (const size_t pct = inner.find('%'); pct != std::string_view::npos) {
            std::string_view zone = inner.substr(pct + 1);
            if (zone.size() >= 2 && zone[0] == '2' && zone[1] == '5') zone.remove_prefix(2);
            if (zone.empty()) return false;
            for (char c : zone) {
                const bool ok = std::isalnum(static_cast<unsigned char>(c)) ||
                                c == '-' || c == '.' || c == '_' || c == '~';
                if (!ok) return false;
            }
            inner = inner.substr(0, pct);
            if (inner.size() < 2) return false;
        }
        if (inner.find(':') == std::string_view::npos) return false;

        int groups = 0;
        bool seen_double_colon = false;
        size_t i = 0;
        if (inner[0] == ':') {
            if (inner.size() < 2 || inner[1] != ':') return false;
            seen_double_colon = true;
            i = 2;
            if (i == inner.size()) return true; // "::"
        }
        while (i < inner.size()) {
            const size_t colon = inner.find(':', i);
            const std::string_view tok =
                (colon == std::string_view::npos) ? inner.substr(i) : inner.substr(i, colon - i);
            if (tok.find('.') != std::string_view::npos) {
                // IPv4-mapped suffix must be the final segment and counts as 2 groups.
                if (colon != std::string_view::npos) return false;
                if (!is_valid_ipv4(tok)) return false;
                groups += 2;
                break;
            }
            if (tok.empty() || tok.size() > 4) return false;
            for (char c : tok) {
                if (!is_hex_digit(c)) return false;
            }
            ++groups;
            if (colon == std::string_view::npos) break;
            if (colon + 1 < inner.size() && inner[colon + 1] == ':') {
                if (seen_double_colon) return false;
                seen_double_colon = true;
                i = colon + 2;
                if (i == inner.size()) break;
            } else {
                i = colon + 1;
                if (i == inner.size()) return false; // trailing single colon
            }
        }
        return seen_double_colon ? (groups < 8) : (groups == 8);
    }

    // DNS rebinding requires a hostname; IPv4 / bracketed IPv6 literals are immune.
    static bool is_ip_literal(std::string_view host_lc) noexcept {
        if (host_lc.empty()) return false;
        if (host_lc.front() == '[') {
            if (host_lc.back() != ']' || host_lc.size() < 4) return false;
            return is_valid_ipv6_inner(host_lc.substr(1, host_lc.size() - 2));
        }
        return is_valid_ipv4(host_lc);
    }

    static bool is_loopback_host(std::string_view host_lc) noexcept {
        return host_lc == "127.0.0.1" || host_lc == "localhost" ||
               host_lc == "[::1]" || host_lc == "::1";
    }

    static std::string extract_host_no_port(std::string_view host_hdr) {
        std::string h = to_lower_trim(host_hdr);
        if (h.empty()) return h;
        if (h.front() == '[') {
            const size_t rb = h.find(']');
            if (rb != std::string::npos) return h.substr(0, rb + 1);
            return h;
        }
        const size_t colon = h.find(':');
        if (colon != std::string::npos && h.find(':', colon + 1) == std::string::npos) {
            return h.substr(0, colon);
        }
        return h;
    }

    static bool parse_origin(std::string_view origin_lc,
                             std::string& out_scheme,
                             std::string& out_host,
                             std::string& out_port_norm) {
        out_scheme.clear();
        out_host.clear();
        out_port_norm.clear();
        std::string_view rest;
        std::string_view default_port;
        if (origin_lc.size() >= 7 && origin_lc.substr(0, 7) == "http://") {
            out_scheme = "http";
            default_port = "80";
            rest = origin_lc.substr(7);
        } else if (origin_lc.size() >= 8 && origin_lc.substr(0, 8) == "https://") {
            out_scheme = "https";
            default_port = "443";
            rest = origin_lc.substr(8);
        } else {
            return false;
        }
        std::string port;
        if (!parse_authority(rest, out_host, port)) return false;
        // Reject bare unbracketed IPv6 in Origin.
        if (out_host.front() != '[' && out_host.find(':') != std::string::npos) return false;
        out_port_norm = (port.empty() || port == default_port) ? std::string() : std::move(port);
        return true;
    }

    static bool is_loopback_origin(std::string_view origin_lc) noexcept {
        std::string scheme, host, port;
        if (!parse_origin(origin_lc, scheme, host, port)) return false;
        return host == "127.0.0.1" || host == "localhost" || host == "[::1]";
    }

    static HostOriginPolicy from_env(const std::string& bind_host) {
        HostOriginPolicy p;
        p.allowed_hosts = {"127.0.0.1", "localhost", "[::1]", "::1"};
        const std::string bh = extract_host_no_port(bind_host);
        p.wildcard_bind = bh.empty() || bh == "0.0.0.0" || bh == "::" || bh == "[::]";
        auto add_host = [&](const std::string& host) {
            if (host.empty()) return;
            if (std::find(p.allowed_hosts.begin(), p.allowed_hosts.end(), host) == p.allowed_hosts.end()) {
                p.allowed_hosts.push_back(host);
            }
            // Bare IPv6 address (e.g. "fd00::5") is sent bracketed ("[fd00::5]") by browsers in Host headers.
            if (host.front() != '[' && host.find(':') != std::string::npos) {
                const std::string bracketed = "[" + host + "]";
                if (std::find(p.allowed_hosts.begin(), p.allowed_hosts.end(), bracketed) == p.allowed_hosts.end()) {
                    p.allowed_hosts.push_back(bracketed);
                }
            }
        };
        if (!p.wildcard_bind) {
            add_host(bh);
        }
        for (auto& h : split_csv_lower(hf::env::get("NEFON_ALLOWED_HOSTS"))) {
            add_host(extract_host_no_port(h));
        }
        p.allowed_origins = split_csv_lower(hf::env::get("NEFON_ALLOWED_ORIGINS"));
        if (const char* ao = hf::env::get("NEFON_ALLOW_ANY_ORIGIN"); ao && ao[0] != '\0') {
            const std::string s = to_lower_trim(ao);
            p.allow_any_origin = (s == "1" || s == "true" || s == "on" || s == "yes");
        }
        return p;
    }

    bool host_allowed(std::string_view host_hdr) const {
        if (allow_any_origin) return true;
        if (host_hdr.empty()) return true; // HTTP/1.0 health checks may omit Host
        std::string host, port;
        if (!parse_authority(host_hdr, host, port)) return false;
        if (host.empty()) return false;
        if (is_loopback_host(host)) return true;
        if (wildcard_bind && is_ip_literal(host)) return true;
        return std::find(allowed_hosts.begin(), allowed_hosts.end(), host) != allowed_hosts.end();
    }

    // Returns true if origin is absent (non-browser client) or allowed.
    // Sets `echo_origin` to the exact Origin string to echo in Access-Control-Allow-Origin.
    // When `host_hdr` is non-empty and passes `host_allowed(host_hdr)`, also accepts true
    // same-origin requests whose authority (host + effective port) matches the Host header.
    bool check_origin(std::string_view origin_hdr,
                      std::string_view host_hdr,
                      std::string& echo_origin) const {
        echo_origin.clear();
        if (allow_any_origin) {
            echo_origin = "*";
            return true;
        }
        if (origin_hdr.empty()) {
            return true;
        }
        std::string orig_lc = to_lower_trim(origin_hdr);
        while (!orig_lc.empty() && orig_lc.back() == '/') orig_lc.pop_back();
        if (orig_lc.empty() || orig_lc == "null") return false;
        std::string orig_scheme, orig_host, orig_port_norm;
        const bool parsed_orig = parse_origin(orig_lc, orig_scheme, orig_host, orig_port_norm);
        if (parsed_orig && (orig_host == "127.0.0.1" || orig_host == "localhost" || orig_host == "[::1]")) {
            echo_origin = std::string(origin_hdr);
            return true;
        }
        if (parsed_orig && !host_hdr.empty() && host_allowed(host_hdr)) {
            std::string hdr_host, hdr_port;
            if (parse_authority(host_hdr, hdr_host, hdr_port)) {
                const std::string_view default_port = (orig_scheme == "https") ? "443" : "80";
                const std::string hdr_port_norm =
                    (hdr_port.empty() || hdr_port == default_port) ? std::string() : std::move(hdr_port);
                if (orig_host == hdr_host && orig_port_norm == hdr_port_norm) {
                    echo_origin = std::string(origin_hdr);
                    return true;
                }
            }
        }
        if (std::find(allowed_origins.begin(), allowed_origins.end(), orig_lc) != allowed_origins.end()) {
            echo_origin = std::string(origin_hdr);
            return true;
        }
        return false;
    }

    bool check_origin(std::string_view origin_hdr, std::string& echo_origin) const {
        return check_origin(origin_hdr, std::string_view{}, echo_origin);
    }
};

// Shared pre-routing security handler used directly by BOTH NemoChonkHttpServer::run()
// and test_sprint_a_hardening so tests always exercise the exact production logic.
template <typename ResponseT>
inline void reject_and_close(ResponseT& res, int status, const char* json_body) {
    res.status = status;
    res.set_header("Connection", "close");
    res.set_content(json_body, "application/json");
}

template <typename RequestT, typename ResponseT>
inline bool apply_pre_routing_policy(
    const RequestT& req,
    ResponseT& res,
    const HostOriginPolicy& host_origin_policy,
    const std::string& required_api_key)
{
    const std::string host_hdr = req.has_header("Host") ? req.get_header_value("Host") : std::string();
    if (!host_origin_policy.host_allowed(host_hdr)) {
        reject_and_close(
            res,
            403,
            "{\"error\":{\"message\":\"Forbidden Host header; set MEGASLOT_ALLOWED_HOSTS to allow custom hostnames\",\"type\":\"forbidden\"}}");
        return true;
    }
    const std::string origin_hdr = req.has_header("Origin") ? req.get_header_value("Origin") : std::string();
    std::string echo_origin;
    if (!host_origin_policy.check_origin(origin_hdr, host_hdr, echo_origin)) {
        reject_and_close(
            res,
            403,
            "{\"error\":{\"message\":\"Forbidden Origin; set MEGASLOT_ALLOWED_ORIGINS to allow cross-origin clients\",\"type\":\"forbidden\"}}");
        return true;
    }
    if (!echo_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", echo_origin);
        if (echo_origin != "*") {
            res.set_header("Vary", "Origin");
        }
    }
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    const std::string req_hdrs = req.has_header("Access-Control-Request-Headers")
        ? req.get_header_value("Access-Control-Request-Headers")
        : "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, X-MegaSlot-Priority, X-Nefon-Priority, X-MegaSlot-Client, X-MegaSlot-Workspace, X-MegaSlot-Effort-Switch";
    res.set_header("Access-Control-Allow-Headers", req_hdrs);
    if (req.method == "OPTIONS") {
        res.status = 204;
        if (req.has_header("Content-Length") || req.has_header("Transfer-Encoding")) {
            res.set_header("Connection", "close");
        }
        return true;
    }
    if (!required_api_key.empty() && !is_api_key_exempt_path(req.path)) {
        const std::string got = extract_api_key_headers(
            req.has_header("Authorization") ? req.get_header_value("Authorization") : std::string(),
            req.has_header("x-api-key") ? req.get_header_value("x-api-key") : std::string());
        if (!const_time_str_eq(got, required_api_key)) {
            res.set_header("WWW-Authenticate", "Bearer");
            reject_and_close(
                res,
                401,
                "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}");
            return true;
        }
    }
    return false;
}

// ============================================================================
// 3. Reasoning-Aware Constrained Decoding (free in [THINK], active on [/THINK])
// ============================================================================

inline std::shared_ptr<const GrammarVocabIndex> build_tekken_grammar_vocab(const TekkenTokenizer& tok) {
    const int V = tok.vocab_size();
    auto decoded = std::make_shared<std::vector<std::string>>(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        (*decoded)[static_cast<size_t>(i)] = tok.decode_one(i, /*skip_special_tokens=*/false);
    }
    return GrammarVocabIndex::from_decoder(
        V,
        static_cast<int>(tok.eos_token_id()),
        [decoded](int64_t id) -> std::string {
            if (id < 0 || static_cast<size_t>(id) >= decoded->size()) return {};
            return (*decoded)[static_cast<size_t>(id)];
        },
        [&tok](int64_t id) -> bool {
            return tok.is_special_token(id);
        });
}

class ReasoningAwareGrammar {
public:
    enum class Phase : uint8_t {
        Disabled = 0,
        AwaitThinkOrBody = 1,
        InThink = 2,
        Constrained = 3,
        FailedOpen = 4,
    };

    ReasoningAwareGrammar() = default;

    void configure(const ResponseFormatSpec& rf,
                   const std::shared_ptr<const GrammarVocabIndex>& vocab,
                   bool thinking_enabled,
                   int64_t think_open_id = 34,
                   int64_t think_close_id = 35)
    {
        grammar_.reset();
        mask_.clear();
        phase_ = Phase::Disabled;
        think_open_id_ = think_open_id;
        think_close_id_ = think_close_id;
        if (!rf.active() || !vocab || !constrained_grammar_enabled()) return;

        if (rf.kind == ResponseFormatSpec::Kind::JsonObject) {
            grammar_ = ConstrainedGrammar::json_object(vocab);
        } else if (rf.kind == ResponseFormatSpec::Kind::JsonSchema) {
            grammar_ = ConstrainedGrammar::json_schema(vocab, rf.schema);
        } else if (rf.kind == ResponseFormatSpec::Kind::Regex) {
            grammar_ = ConstrainedGrammar::regex(vocab, rf.pattern);
        }
        if (!grammar_) return;

        mask_.assign(static_cast<size_t>(grammar_->mask_words()), 0u);
        phase_ = thinking_enabled ? Phase::AwaitThinkOrBody : Phase::Constrained;
    }

    bool has_grammar() const noexcept { return grammar_ != nullptr; }
    Phase phase() const noexcept { return phase_; }

    // True when the NEXT sampled token must be masked by the grammar.
    // Returns false when Disabled, InThink (100% free thinking!), FailedOpen, or finished.
    bool should_mask() const noexcept {
        if (!grammar_ || grammar_->finished()) return false;
        return phase_ == Phase::Constrained || phase_ == Phase::AwaitThinkOrBody;
    }

    // Observe every emitted token (including forced tokens from ThinkBudget::force_close).
    void observe(int64_t tok_id) {
        if (!grammar_ || phase_ == Phase::Disabled || phase_ == Phase::FailedOpen) return;

        if (phase_ == Phase::AwaitThinkOrBody) {
            if (tok_id == think_open_id_) {
                phase_ = Phase::InThink;
                return;
            }
            phase_ = Phase::Constrained;
            if (!grammar_->accept_token(tok_id)) {
                phase_ = Phase::FailedOpen;
            }
            return;
        }
        if (phase_ == Phase::InThink) {
            if (tok_id == think_close_id_) {
                phase_ = Phase::Constrained;
            }
            return;
        }
        if (phase_ == Phase::Constrained) {
            if (!grammar_->accept_token(tok_id)) {
                phase_ = Phase::FailedOpen;
            }
        }
    }

    // Fill current allowed-token bitmask. When AwaitThinkOrBody, also permits `[THINK]`.
    const uint32_t* current_mask() {
        if (!should_mask()) return nullptr;
        grammar_->fill_mask(mask_.data());
        if (phase_ == Phase::AwaitThinkOrBody &&
            think_open_id_ >= 0 &&
            think_open_id_ < grammar_->vocab().vocab_size) {
            const int tid = static_cast<int>(think_open_id_);
            mask_[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
        }
        return mask_.data();
    }

    // Preview the body grammar mask directly (used when ThinkBudget::force_close evaluates
    // [/THINK] immediately before emitting the forced tokens into observe()).
    const uint32_t* body_mask_preview() {
        if (!grammar_ || grammar_->finished() || phase_ == Phase::FailedOpen) return nullptr;
        grammar_->fill_mask(mask_.data());
        return mask_.data();
    }

    // Check deterministic single-token forced fast-path (only in Constrained phase).
    bool try_forced_token(const uint32_t* m, int64_t& out_tok) const {
        if (phase_ != Phase::Constrained || !grammar_ || !m) return false;
        return grammar_->forced_token_of(m, out_tok) == 1;
    }

    const ConstrainedGrammar* grammar() const noexcept { return grammar_.get(); }

    // Packet #18 / 3D: speculation inside the constrained body. Both calls leave the grammar state untouched.
    bool can_speculate() const noexcept { return grammar_ && phase_ == Phase::Constrained && !grammar_->finished(); }
    int legal_draft_prefix(const int32_t* drafts, int K) {
        return can_speculate() ? spec_grammar::legal_prefix(*grammar_, drafts, K) : 0;
    }
    void fill_row_masks(const int32_t* drafts, int K, uint32_t* masks, int stride_words) {
        (void)spec_grammar::plan_rows(*grammar_, drafts, K, masks, stride_words);
    }
    // Wave-95 (Invention AD): inspect up to `budget` consecutive H=0 forced tokens while
    // leaving the automaton state untouched (guaranteed Checkpoint restore).
    template <typename BarrierPred>
    spec_grammar::ForcedRunResult collect_forced_run(
        int budget,
        int vocab_limit,
        int32_t banned_tok,
        int32_t banned_tok2,
        bool mask_reserved_992_995,
        BarrierPred&& is_barrier,
        std::vector<uint32_t>& scratch_mask)
    {
        if (!can_speculate()) return {};
        return spec_grammar::collect_forced_run(
            *grammar_, budget, vocab_limit, banned_tok, banned_tok2, mask_reserved_992_995,
            std::forward<BarrierPred>(is_barrier), scratch_mask);
    }

private:
    ConstrainedGrammar::Ptr grammar_;
    std::vector<uint32_t> mask_;
    Phase phase_ = Phase::Disabled;
    int64_t think_open_id_ = 34;
    int64_t think_close_id_ = 35;
};

// ============================================================================
// 4. Opt-In NoWait Hesitation-Suppression + [/THINK] Prior-Ramp (Default OFF)
// ============================================================================

inline const std::vector<std::string>& default_nowait_hesitation_strings() {
    static const std::vector<std::string> kStrings = {
        "Wait", " Wait",
        "Actually", " Actually",
        "Hmm", " Hmm",
        "Alternatively", " Alternatively"
    };
    return kStrings;
}

inline std::vector<int32_t> resolve_nowait_token_ids(const TekkenTokenizer& tok) {
    std::vector<int32_t> ids;
    const int V = tok.vocab_size();
    // Opus #21: four English hesitation words plus the DE/EN overthink markers (arXiv:2606.00206).
    std::vector<std::string> targets = default_nowait_hesitation_strings();
    for (std::string& w : overthink_markers_from_env(hf::env::get("NEFON_OVERTHINK_MARKERS"))) {
        targets.push_back(std::move(w));
    }
    for (const std::string& w : targets) {
        auto enc = tok.tokenize_segment(w, /*allow_special=*/false);
        if (enc.size() == 1 && enc[0] >= 0 && enc[0] < V && !tok.is_special_token(enc[0])) {
            ids.push_back(static_cast<int32_t>(enc[0]));
        }
    }
    for (int i = 0; i < V; ++i) {
        if (tok.is_special_token(i)) continue;
        const std::string d = tok.decode_one(i, /*skip_special_tokens=*/false);
        if (d.empty() || d.size() > 16) continue;
        if (std::find(targets.begin(), targets.end(), d) != targets.end()) {
            ids.push_back(static_cast<int32_t>(i));
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

struct NoWaitBiasController {
    float nowait_bias = 0.0f;      // > 0: subtract from hesitation tokens during in_think
    float think_close_ramp = 0.0f; // > 0: linear boost on [/THINK] from 50%..100% think budget
    int32_t think_close_id = 35;
    const std::vector<int32_t>* hesitation_ids = nullptr;

    bool configured() const noexcept {
        return (nowait_bias > 0.0f && hesitation_ids && !hesitation_ids->empty()) ||
               (think_close_ramp > 0.0f && think_close_id >= 0);
    }

    float compute_close_boost(bool in_think, int think_used, int think_limit) const noexcept {
        if (!in_think || think_close_ramp <= 0.0f || think_limit <= 0) return 0.0f;
        const float half = 0.5f * static_cast<float>(think_limit);
        const float u = static_cast<float>(think_used);
        if (u <= half) return 0.0f;
        const float denom = std::max(1.0f, static_cast<float>(think_limit) - half);
        const float frac = std::clamp((u - half) / denom, 0.0f, 1.0f);
        return think_close_ramp * frac;
    }

    bool active_now(bool in_think, int think_used, int think_limit) const noexcept {
        if (!in_think) return false;
        if (nowait_bias > 0.0f && hesitation_ids && !hesitation_ids->empty()) return true;
        return compute_close_boost(in_think, think_used, think_limit) > 0.0f;
    }

    void append_active_biases(
        bool in_think,
        int think_used,
        int think_limit,
        int vocab_size,
        int32_t banned_tok,
        std::vector<int32_t>& out_ids,
        std::vector<float>& out_vals) const
    {
        if (!in_think) return;
        if (nowait_bias > 0.0f && hesitation_ids) {
            const float neg = -std::fabs(nowait_bias);
            for (int32_t tid : *hesitation_ids) {
                if (tid >= 0 && tid < vocab_size && tid != banned_tok) {
                    out_ids.push_back(tid);
                    out_vals.push_back(neg);
                }
            }
        }
        const float boost = compute_close_boost(in_think, think_used, think_limit);
        if (boost > 0.0f && think_close_id >= 0 && think_close_id < vocab_size && think_close_id != banned_tok) {
            out_ids.push_back(think_close_id);
            out_vals.push_back(boost);
        }
    }

    void apply_to_host_logits(
        float* logits,
        int vocab_size,
        bool in_think,
        int think_used,
        int think_limit) const noexcept
    {
        if (!logits || !in_think || vocab_size <= 0) return;
        if (nowait_bias > 0.0f && hesitation_ids) {
            const float neg = -std::fabs(nowait_bias);
            for (int32_t tid : *hesitation_ids) {
                if (tid >= 0 && tid < vocab_size) {
                    logits[tid] += neg;
                }
            }
        }
        const float boost = compute_close_boost(in_think, think_used, think_limit);
        if (boost > 0.0f && think_close_id >= 0 && think_close_id < vocab_size) {
            logits[think_close_id] += boost;
        }
    }
};

// ============================================================================
// 5. Opt-In SwiReasoning + SpecReason [/THINK] Early-Exit (Default OFF = 0.0)
// ============================================================================

struct ThinkEarlyExitController {
    float mtp_think_exit_prob = 0.0f; // 0.0 = OFF; (0, 1] triggers on MTP d=0 [/THINK]
    float entropy_think_exit = 0.0f;  // 0.0 = OFF; (0, 2] triggers after N low-uncertainty steps
    int min_think_tokens = 32;        // minimum [THINK] tokens before early-exit can fire
    int entropy_steps = 8;            // consecutive low-uncertainty steps required
    int64_t think_close_id = 35;

    int low_entropy_streak = 0;
    bool triggered_mtp = false;
    bool triggered_entropy = false;

    bool enabled() const noexcept {
        return mtp_think_exit_prob > 0.0f || entropy_think_exit > 0.0f;
    }

    void reset() noexcept {
        low_entropy_streak = 0;
        triggered_mtp = false;
        triggered_entropy = false;
    }

    bool eligible(bool in_think, int think_used) const noexcept {
        return enabled() && in_think && think_used >= std::max(0, min_think_tokens);
    }

    // SpecReason-style probe: if MTP d=0 draft head predicts [/THINK] with
    // probability >= mtp_think_exit_prob after min_think_tokens, trigger exit.
    bool check_mtp_draft(bool in_think, int think_used, int64_t d0_tok, float d0_prob) noexcept {
        if (mtp_think_exit_prob <= 0.0f || !in_think || think_used < std::max(0, min_think_tokens)) {
            return false;
        }
        if (d0_tok == think_close_id && d0_prob >= mtp_think_exit_prob && !std::isnan(d0_prob)) {
            triggered_mtp = true;
            return true;
        }
        return false;
    }

    // SwiReasoning-style low-entropy collapse: uncertainty (e.g. 1 - top1_prob or H)
    // stays <= entropy_think_exit for `entropy_steps` consecutive think tokens after min_think_tokens.
    bool observe_uncertainty(bool in_think, int think_used, float uncertainty) noexcept {
        if (entropy_think_exit <= 0.0f) return false;
        if (!in_think || think_used < std::max(0, min_think_tokens) ||
            !(uncertainty >= 0.0f) || std::isnan(uncertainty)) {
            low_entropy_streak = 0;
            return false;
        }
        if (uncertainty <= entropy_think_exit) {
            ++low_entropy_streak;
            if (low_entropy_streak >= std::max(1, entropy_steps)) {
                triggered_entropy = true;
                return true;
            }
        } else {
            low_entropy_streak = 0;
        }
        return false;
    }

    bool observe_top1_prob(bool in_think, int think_used, float top1_prob) noexcept {
        if (!(top1_prob >= 0.0f && top1_prob <= 1.0001f) || std::isnan(top1_prob)) {
            low_entropy_streak = 0;
            return false;
        }
        const float u = std::max(0.0f, 1.0f - std::min(1.0f, top1_prob));
        return observe_uncertainty(in_think, think_used, u);
    }
};

// ============================================================================
// 5b. Persistent Thinking / True Continuous Self-Verification (Astra-Style)
// ============================================================================
// Triggered by `reasoning_effort: "persistent"` (or `"infinity"` / `"unlimited"`),
// `"persistent": true`, `"reasoning": {"persistent": true}`, or OpenAI
// Responses-style `"reasoning": {"experimental": {"persistent": {...}}}`.
// Disables artificial thinking brakes (`think_budget = -1`, `nowait_bias = 0`,
// `early_exit = 0`) and runs inside a single continuous `[THINK] ... [/THINK] <answer>`
// generation with:
//   - optional wall-clock deadline (`persistent_timeout_s` / `reasoning.experimental.persistent.deadline`)
//   - optional periodic clock reminder cue (`[Time remaining: Ns]`)
//   - autonomous continuous goal-satisfaction verification (until `[VERIFIED]` / `[GOAL_MET]`
//     emitted AFTER a cue, or `max_checks`, or deadline, or anti-loop)
//   - backwards-compatible fixed `persistent_verify_passes >= 0` override
//   - zero-allocation anti-loop degeneration guard inside `[THINK]`
inline bool is_persistent_effort_string(const std::string& raw) noexcept {
    return raw == "persistent" || raw == "infinity" || raw == "unlimited";
}

inline double parse_duration_seconds(const std::string& raw) noexcept {
    constexpr double kMaxSeconds = 86400.0; // 24h cap
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b >= e) return 0.0;
    if (raw[b] == '-' || raw[b] == '+') return 0.0;

    // Parse unsigned decimal number (digits, optional '.' and fractional digits).
    // Cap accumulator against overflow to inf while preserving precision for ms units.
    constexpr double kAccumCap = kMaxSeconds * 1000.0;
    size_t p = b;
    bool any_digit = false;
    double value = 0.0;
    while (p < e && std::isdigit(static_cast<unsigned char>(raw[p]))) {
        if (value <= kAccumCap) {
            value = value * 10.0 + static_cast<double>(raw[p] - '0');
            if (value > kAccumCap) value = kAccumCap + 1.0;
        }
        any_digit = true;
        ++p;
    }
    if (p < e && raw[p] == '.') {
        ++p;
        double scale = 0.1;
        while (p < e && std::isdigit(static_cast<unsigned char>(raw[p]))) {
            if (value <= kAccumCap) {
                value += static_cast<double>(raw[p] - '0') * scale;
            }
            scale *= 0.1;
            any_digit = true;
            ++p;
        }
    }
    if (!any_digit || !std::isfinite(value) || value <= 0.0) return 0.0;

    // Optional whitespace between number and unit.
    while (p < e && std::isspace(static_cast<unsigned char>(raw[p]))) ++p;
    std::string unit;
    unit.reserve(e - p);
    for (size_t i = p; i < e; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (!std::isalpha(c)) return 0.0;
        unit.push_back(static_cast<char>(std::tolower(c)));
    }

    double mult = 1.0;
    if (unit.empty() || unit == "s" || unit == "sec" || unit == "secs" ||
        unit == "second" || unit == "seconds") {
        mult = 1.0;
    } else if (unit == "ms" || unit == "msec" || unit == "msecs" ||
               unit == "millisecond" || unit == "milliseconds") {
        mult = 0.001;
    } else if (unit == "m" || unit == "min" || unit == "mins" ||
               unit == "minute" || unit == "minutes") {
        mult = 60.0;
    } else if (unit == "h" || unit == "hr" || unit == "hrs" ||
               unit == "hour" || unit == "hours") {
        mult = 3600.0;
    } else if (unit == "d" || unit == "day" || unit == "days") {
        mult = 86400.0;
    } else {
        return 0.0;
    }

    const double secs = value * mult;
    if (!std::isfinite(secs) || secs <= 0.0) return 0.0;
    return std::min(secs, kMaxSeconds);
}

inline double parse_duration_json_seconds(const nlohmann::json& v) noexcept {
    constexpr double kMaxSeconds = 86400.0;
    if (v.is_number()) {
        const double s = v.get<double>();
        if (!std::isfinite(s) || s <= 0.0) return 0.0;
        return std::min(s, kMaxSeconds);
    }
    if (v.is_string()) {
        return parse_duration_seconds(v.get<std::string>());
    }
    return 0.0;
}

inline double extract_persistent_deadline_seconds(const nlohmann::json& body) noexcept {
    if (!body.is_object()) return 0.0;
    if (body.contains("persistent_timeout_s")) {
        return parse_duration_json_seconds(body["persistent_timeout_s"]);
    }
    if (body.contains("max_think_seconds")) {
        return parse_duration_json_seconds(body["max_think_seconds"]);
    }
    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        const auto& r = body["reasoning"];
        if (r.contains("experimental") && r["experimental"].is_object()) {
            const auto& exp = r["experimental"];
            if (exp.contains("persistent") && exp["persistent"].is_object()) {
                const auto& p = exp["persistent"];
                if (p.contains("deadline")) {
                    return parse_duration_json_seconds(p["deadline"]);
                }
            }
        }
    }
    return 0.0;
}

inline double extract_persistent_clock_interval_seconds(const nlohmann::json& body) noexcept {
    if (!body.is_object()) return 0.0;
    if (body.contains("persistent_clock_interval_s")) {
        return parse_duration_json_seconds(body["persistent_clock_interval_s"]);
    }
    return 0.0;
}

inline bool is_persistent_reasoning_request(
    const nlohmann::json& body,
    const std::string& raw_effort) noexcept
{
    if (is_persistent_effort_string(raw_effort)) return true;
    if (!body.is_object()) return false;
    if (body.contains("persistent") && body["persistent"].is_boolean() &&
        body["persistent"].get<bool>()) {
        return true;
    }
    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        const auto& r = body["reasoning"];
        if (r.contains("persistent") && r["persistent"].is_boolean() && r["persistent"].get<bool>()) {
            return true;
        }
        if (r.contains("effort") && r["effort"].is_string() &&
            is_persistent_effort_string(r["effort"].get<std::string>())) {
            return true;
        }
        if (r.contains("experimental") && r["experimental"].is_object()) {
            const auto& exp = r["experimental"];
            if (exp.contains("persistent")) {
                if (exp["persistent"].is_object()) return true;
                if (exp["persistent"].is_boolean() && exp["persistent"].get<bool>()) return true;
            }
        }
    }
    return false;
}

inline const char* default_persistent_verify_cue() noexcept {
    return "\nWait, let me double-check every step, edge case, and calculation before finalizing.\n";
}

inline const char* default_persistent_continuous_cue() noexcept {
    return "\nWait — before finalizing, strictly verify every requirement, edge case, and calculation against the original prompt. If any gap or mistake remains, fix it now and re-verify; ONLY once everything is 100% verified, write [VERIFIED] and close thinking.\n";
}

inline const char* default_persistent_tool_verify_cue() noexcept {
    return "\nWait — before finalizing, strictly verify every number, contradiction, and requirement against all evidence. If any gap, discrepancy, or unverified claim remains, close your reasoning first and call the appropriate tool, or re-check carefully; ONLY once 100% verified emit [VERIFIED] and give the final answer.\n";
}

inline std::string select_persistent_verify_cue(
    bool has_active_tools,
    bool continuous,
    const std::string& custom_cue)
{
    if (!custom_cue.empty()) return custom_cue;
    if (has_active_tools) return std::string(default_persistent_tool_verify_cue());
    return std::string(continuous
        ? default_persistent_continuous_cue()
        : default_persistent_verify_cue());
}

inline bool contains_ascii_ci(const std::string& haystack, const char* needle) noexcept {
    if (!needle || !needle[0]) return false;
    size_t nlen = 0;
    while (needle[nlen] != '\0') ++nlen;
    if (haystack.size() < nlen) return false;
    const size_t limit = haystack.size() - nlen;
    for (size_t i = 0; i <= limit; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            const unsigned char hc = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char nc = static_cast<unsigned char>(needle[j]);
            if (std::tolower(hc) != std::tolower(nc)) break;
        }
        if (j == nlen) return true;
    }
    return false;
}

// Count non-overlapping ASCII-case-insensitive occurrences of `needle` in `haystack`.
inline int count_ascii_ci_occurrences(const std::string& haystack, const char* needle) noexcept {
    if (!needle || !needle[0]) return 0;
    size_t nlen = 0;
    while (needle[nlen] != '\0') ++nlen;
    if (haystack.size() < nlen) return 0;
    int hits = 0;
    size_t i = 0;
    const size_t limit = haystack.size() - nlen;
    while (i <= limit) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            const unsigned char hc = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char nc = static_cast<unsigned char>(needle[j]);
            if (std::tolower(hc) != std::tolower(nc)) break;
        }
        if (j == nlen) {
            ++hits;
            i += nlen; // non-overlapping
        } else {
            ++i;
        }
    }
    return hits;
}

// B4 negation guard: true when a lowercased word preceding a goal-met marker negates
// it ("not", "yet", "never", "without", "unverified", or an "n't" contraction).
inline bool persistent_marker_word_is_negation(const char* word, size_t wlen) noexcept {
    static constexpr const char* kNegations[] = {
        "not", "yet", "never", "without", "unverified",
    };
    for (const char* n : kNegations) {
        size_t nlen = 0;
        while (n[nlen] != '\0') ++nlen;
        if (nlen != wlen) continue;
        bool eq = true;
        for (size_t i = 0; i < wlen; ++i) {
            if (word[i] != n[i]) { eq = false; break; }
        }
        if (eq) return true;
    }
    return wlen >= 3 && word[wlen - 3] == 'n' && word[wlen - 2] == '\'' && word[wlen - 1] == 't';
}

// B4 (Opus Window #1) + B-3.4b (Opus Window #1 re-audit P2): exact goal-met
// marker rule. A bracketed marker ([VERIFIED] / [GOAL_MET], ASCII
// case-insensitive) counts ONLY when, after right-trimming trailing whitespace
// and repeatedly stripping trailing sentence punctuation ('.', '!', ',', ';',
// ':') and markdown/emphasis wrappers ('*', '_', backtick, '"', '\'', ')')
// interleaved with whitespace, the text ENDS with the marker. This covers both
// accepted shapes: the marker as the last token ("... all verified [VERIFIED]")
// and the marker on a line by itself as the last non-empty line ("...\n[VERIFIED]\n"),
// plus wrapped forms ("**[VERIFIED]**", "`[VERIFIED]`", "\"[VERIFIED]\"").
// B-3.4b: '?' is deliberately NOT stripped — "Is this [VERIFIED]?" asks about
// the marker instead of declaring it, so it must NOT count as goal met. A marker
// embedded mid-sentence with text after it never counts, so restating the
// instructions (both default cues contain "[VERIFIED]" mid-text) or writing
// "I will emit [VERIFIED] later" cannot false-trigger goal_met. Negation guard:
// when one of the up-to-two words preceding the marker on the SAME line and the
// SAME sentence is a negation (see persistent_marker_word_is_negation), the
// marker does not count, so "Not yet [VERIFIED]" is not a goal-met signal;
// B-3.4b: the backward scan stops at sentence boundaries ('.', '!', '?', ';'),
// so "No open issues yet. [VERIFIED]" IS accepted (the negation belongs
// to the previous sentence). B4 (Opus Window #2 P2): ':' is deliberately NOT
// a boundary — "Not yet: [VERIFIED]" keeps the negation in the SAME sentence
// and must NOT count as goal met. (This end-anchored rule subsumes the old 64-char
// tail-window substring check: an end-anchored marker always lies within it.)
inline bool has_persistent_goal_met_marker(const std::string& text) noexcept {
    size_t end = text.size();
    for (;;) {
        while (end > 0 && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
        if (end == 0) return false;
        const char c = text[end - 1];
        if (c == '.' || c == '!' || c == ',' || c == ';' || c == ':' ||
            c == '*' || c == '_' || c == '`' || c == '"' || c == '\'' ||
            c == ')') {
            --end;
            continue;
        }
        break;
    }
    static constexpr const char* kMarkers[] = {"[VERIFIED]", "[GOAL_MET]"};
    for (const char* m : kMarkers) {
        size_t mlen = 0;
        while (m[mlen] != '\0') ++mlen;
        if (end < mlen) continue;
        const size_t mstart = end - mlen;
        bool eq = true;
        for (size_t i = 0; i < mlen; ++i) {
            if (std::tolower(static_cast<unsigned char>(text[mstart + i])) !=
                std::tolower(static_cast<unsigned char>(m[i]))) {
                eq = false;
                break;
            }
        }
        if (!eq) continue;
        // Negation guard: scan back up to 2 words on the same line (never cross
        // '\n') and never across a sentence boundary ('.', '!', '?', ';' — B4:
        // ':' is NOT a boundary, so "Not yet: [VERIFIED]" stays negated),
        // so "No open issues yet. [VERIFIED]" is accepted while
        // "Not yet [VERIFIED]" is still rejected.
        size_t pos = mstart;
        for (int w = 0; w < 2; ++w) {
            bool sentence_boundary = false;
            while (pos > 0 && text[pos - 1] != '\n' &&
                   !std::isalnum(static_cast<unsigned char>(text[pos - 1])) &&
                   text[pos - 1] != '\'') {
                const char c = text[pos - 1];
                // B4 (Opus Window #2 P2): ':' is NOT a sentence boundary here —
                // "Not yet: [VERIFIED]" must keep its negation (same sentence).
                if (c == '.' || c == '!' || c == '?' || c == ';') {
                    sentence_boundary = true;
                    break;
                }
                --pos;
            }
            if (sentence_boundary) break;
            if (pos == 0 || text[pos - 1] == '\n') break;
            size_t wend = pos;
            while (pos > 0 && text[pos - 1] != '\n' &&
                   (std::isalnum(static_cast<unsigned char>(text[pos - 1])) ||
                    text[pos - 1] == '\'')) {
                --pos;
            }
            const size_t wlen = wend - pos;
            if (wlen == 0 || wlen > 15) continue;
            char word[16];
            for (size_t i = 0; i < wlen; ++i) {
                word[i] = static_cast<char>(
                    std::tolower(static_cast<unsigned char>(text[pos + i])));
            }
            if (persistent_marker_word_is_negation(word, wlen)) return false;
        }
        return true;
    }
    return false;
}

// P1 (Opus Packet #8): lenient read of the request's tool_choice — true when the client
// explicitly disabled tools for this round ("none" string or {"type":"none"} object).
// Used ONLY for persistent-verifier cue selection; full validation/throwing still happens
// in parse_tool_choice (server_helpers.hpp), so this never changes tool handling itself.
inline bool tool_choice_json_is_none(const nlohmann::json& body) noexcept
{
    try {
        if (!body.is_object()) return false;
        const auto it = body.find("tool_choice");
        if (it == body.end() || it->is_null()) return false;
        std::string s;
        if (it->is_string()) {
            s = it->get<std::string>();
        } else if (it->is_object()) {
            const auto t = it->find("type");
            if (t == it->end() || !t->is_string()) return false;
            s = t->get<std::string>();
        } else {
            return false;
        }
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s == "none";
    } catch (...) {
        return false;
    }
}

// P1 (Opus Packet #8) + B3 (Opus Window #1): true when one of the last 2 role=="tool"
// messages AFTER the last role=="user" message carries the client's tool-budget
// exhaustion notice ("[STUDIO NOTICE: Tool budget ... further tool calls are disabled").
// The backwards scan stops at the first user message, so a stale notice from an
// earlier turn (before a new user message) is ignored. When set, the persistent
// verifier must NOT keep
// nudging the model to "call the appropriate tool" — that instruction contradicts the
// notice and was the root cause of the 2026-12-23 21:42 CET persist echo-loop (50K chars
// of alternating cue/NOTICE echo persisted into the visible answer). OpenAI-shaped
// messages; content may be a string or an array of content parts. Defensive: never throws.
inline bool messages_indicate_tool_budget_exhausted(const nlohmann::json& body) noexcept
{
    try {
        if (!body.is_object()) return false;
        const auto mit = body.find("messages");
        if (mit == body.end() || !mit->is_array()) return false;
        const auto& msgs = *mit;
        int tool_msgs_seen = 0;
        for (size_t i = msgs.size(); i-- > 0 && tool_msgs_seen < 2;) {
            const auto& m = msgs[i];
            if (!m.is_object()) continue;
            const auto rit = m.find("role");
            if (rit == m.end() || !rit->is_string()) continue;
            const std::string role = rit->get<std::string>();
            // B3: stop at the first role=="user" message — only tool messages after
            // the last user message are considered (stale notices are ignored).
            if (role == "user") break;
            if (role != "tool") continue;
            ++tool_msgs_seen;
            const auto cit = m.find("content");
            if (cit == m.end() || cit->is_null()) continue;
            std::string content;
            if (cit->is_string()) {
                content = cit->get<std::string>();
            } else {
                content = cit->dump();
            }
            if (contains_ascii_ci(content, "[STUDIO NOTICE: Tool budget")) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

// Zero-allocation degenerate loop detection over chronological recent think token IDs.
// Returns true if the trailing `ngram_len`-token sequence contains at least
// `min_distinct` distinct token IDs (ignoring horizontal rules / padding / zeros)
// and occurs >= `min_repeats` non-overlapping times within `tokens[0..count-1]`.
inline bool detect_think_loop(
    const int64_t* tokens,
    int count,
    int ngram_len = 24,
    int min_repeats = 3,
    int min_distinct = 4) noexcept
{
    if (!tokens || count <= 0 || ngram_len <= 0 || min_repeats < 2) return false;
    if (count < ngram_len * min_repeats) return false;
    const int pat_start = count - ngram_len;
    const int64_t* pat = tokens + pat_start;
    if (min_distinct > 1) {
        int distinct = 0;
        for (int i = 0; i < ngram_len; ++i) {
            bool seen = false;
            for (int j = 0; j < i; ++j) {
                if (pat[j] == pat[i]) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                ++distinct;
                if (distinct >= min_distinct) break;
            }
        }
        if (distinct < min_distinct) return false;
    }
    int hits = 1;
    int pos = pat_start - ngram_len;
    while (pos >= 0) {
        bool eq = true;
        for (int j = 0; j < ngram_len; ++j) {
            if (tokens[pos + j] != pat[j]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            ++hits;
            if (hits >= min_repeats) return true;
            pos -= ngram_len;
        } else {
            --pos;
        }
    }
    return false;
}

struct ThinkLoopDetector {
    static constexpr int kWindowCap = 1024;
    static constexpr int kDefaultNGram = 24;
    static constexpr int kDefaultMinRepeats = 3;
    static constexpr int kPromptQuoteMinRepeats = 6;
    static constexpr int kDefaultMinDistinct = 4;
    static constexpr size_t kPromptSeedTailCap = 4096;

    std::array<int64_t, kWindowCap> ring{};
    int head = 0;
    int count = 0;
    std::unordered_set<uint64_t> prompt_ngrams;
    int prompt_ngram_len = 0;

    static uint64_t hash_ngram(const int64_t* toks, int len) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < len; ++i) {
            const uint64_t u = static_cast<uint64_t>(toks[i]);
            for (int shift = 0; shift < 64; shift += 8) {
                h ^= (u >> shift) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    void reset() noexcept {
        head = 0;
        count = 0;
        prompt_ngrams.clear();
        prompt_ngram_len = 0;
    }

    void seed_prompt_tokens(
        const int64_t* prompt_toks,
        size_t n,
        int ngram_len = kDefaultNGram)
    {
        prompt_ngrams.clear();
        prompt_ngram_len = 0;
        if (!prompt_toks || ngram_len <= 0 || n < static_cast<size_t>(ngram_len)) {
            return;
        }
        const size_t start = (n > kPromptSeedTailCap) ? (n - kPromptSeedTailCap) : 0;
        const size_t span = n - start;
        if (span < static_cast<size_t>(ngram_len)) {
            return;
        }
        const size_t windows = span - static_cast<size_t>(ngram_len) + 1;
        prompt_ngrams.reserve(windows);
        for (size_t i = 0; i < windows; ++i) {
            prompt_ngrams.insert(hash_ngram(prompt_toks + start + i, ngram_len));
        }
        prompt_ngram_len = ngram_len;
    }

    void push(int64_t tok) noexcept {
        ring[static_cast<size_t>(head)] = tok;
        head = (head + 1) % kWindowCap;
        if (count < kWindowCap) ++count;
    }

    bool is_looping(
        int ngram_len = kDefaultNGram,
        int min_repeats = kDefaultMinRepeats,
        int min_distinct = kDefaultMinDistinct,
        bool apply_prompt_quote_raise = true) const noexcept
    {
        if (count < ngram_len * min_repeats) return false;
        int64_t linear[kWindowCap];
        const int start = (count < kWindowCap) ? 0 : head;
        for (int i = 0; i < count; ++i) {
            linear[i] = ring[static_cast<size_t>((start + i) % kWindowCap)];
        }
        int eff_min_repeats = min_repeats;
        if (apply_prompt_quote_raise && !prompt_ngrams.empty() && ngram_len == prompt_ngram_len && count >= ngram_len) {
            const uint64_t pat_h = hash_ngram(linear + count - ngram_len, ngram_len);
            if (prompt_ngrams.find(pat_h) != prompt_ngrams.end()) {
                eff_min_repeats = std::max(min_repeats * 2, kPromptQuoteMinRepeats);
            }
        }
        return detect_think_loop(linear, count, ngram_len, eff_min_repeats, min_distinct);
    }
};

// Speculative Phase-Barrier: truncate any draft chain (MTP, suffix, hybrid, n-gram, GAAD)
// immediately before its first phase-changing token ([THINK], [/THINK], [EOS], or extra stop).
// Returns safe draft length in [0, draft_k] so phase transitions are evaluated cleanly as the
// single pending token without triggering expensive truncate_to() full-history replays.
template <typename IsStopFn>
inline int apply_speculative_phase_barrier(
    const int32_t* draft_ids,
    int draft_k,
    int64_t think_open_id,
    int64_t think_close_id,
    int64_t eos_id,
    IsStopFn&& is_stop) noexcept
{
    if (!draft_ids || draft_k <= 0) return 0;
    for (int i = 0; i < draft_k; ++i) {
        const int64_t tid = static_cast<int64_t>(draft_ids[i]);
        if ((think_open_id >= 0 && tid == think_open_id) ||
            (think_close_id >= 0 && tid == think_close_id) ||
            (eos_id >= 0 && tid == eos_id) ||
            is_stop(tid)) {
            return i;
        }
    }
    return draft_k;
}

inline int apply_speculative_phase_barrier(
    const int32_t* draft_ids,
    int draft_k,
    int64_t think_open_id,
    int64_t think_close_id,
    int64_t eos_id) noexcept
{
    return apply_speculative_phase_barrier(
        draft_ids, draft_k, think_open_id, think_close_id, eos_id,
        [](int64_t) noexcept { return false; });
}

// B1 (Opus Window #1): known cue/notice fragments whose repeated echo inside the
// visible content text indicates the persistent-verifier echo loop (2026-12-23
// incident: 50K chars of alternating cue / STUDIO NOTICE echo) rather than valid
// structured output. Matched ASCII-case-insensitively against recent content text;
// returns the maximum occurrence count over all fragments.
inline int count_cue_notice_fragment_repeats(const std::string& recent_content_text) noexcept {
    static constexpr const char* kFragments[] = {
        "strictly verify every number",
        "strictly verify every requirement",
        "STUDIO NOTICE: Tool budget",
        "Wait — before finalizing",
        "ONLY once 100% verified emit [VERIFIED]",
    };
    int best = 0;
    for (const char* f : kFragments) {
        const int c = count_ascii_ci_occurrences(recent_content_text, f);
        if (c > best) best = c;
    }
    return best;
}

// B3 (Opus Window #2 P2): Unicode-aware letter detection for the content loop
// guard's lexical-density metric. The old byte scan counted only ASCII a-z/A-Z,
// so paragraph loops in Cyrillic, CJK, Hangul, kana or Latin-1 text never
// reached the 300‰ lexical gate and were never cut. Decodes UTF-8 properly
// (invalid/truncated sequences are skipped and never count as letters) and
// treats these code-point ranges as alphabetic:
//   - ASCII A-Z / a-z
//   - Latin-1 letters U+00C0..U+00D6, U+00D8..U+00F6, U+00F8..U+00FF (excl. x/div)
//   - Latin Extended-A/B U+0100..U+024F
//   - Greek U+0391..U+03A9, U+03B1..U+03C9
//   - Cyrillic U+0400..U+04FF
//   - Armenian U+0531..U+0556, Hebrew U+05D0..U+05EA, Arabic U+0621..U+064A
//   - Hangul Jamo U+1100..U+11FF, Hangul syllables U+AC00..U+D7AF
//   - Hiragana U+3041..U+3096, Katakana U+30A1..U+30FA
//   - CJK Ext-A U+3400..U+4DBF, CJK unified ideographs U+4E00..U+9FFF
inline bool is_unicode_letter_cp(uint32_t cp) noexcept {
    if (cp < 0x80) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    }
    return (cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) ||
           (cp >= 0x00F8 && cp <= 0x00FF) || (cp >= 0x0100 && cp <= 0x024F) ||
           (cp >= 0x0391 && cp <= 0x03A9) || (cp >= 0x03B1 && cp <= 0x03C9) ||
           (cp >= 0x0400 && cp <= 0x04FF) || (cp >= 0x0531 && cp <= 0x0556) ||
           (cp >= 0x05D0 && cp <= 0x05EA) || (cp >= 0x0621 && cp <= 0x064A) ||
           (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3041 && cp <= 0x3096) ||
           (cp >= 0x30A1 && cp <= 0x30FA) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF);
}

// True when the decoded piece contains at least one letter (ASCII or Unicode;
// see is_unicode_letter_cp). UTF-8 is decoded sequence by sequence; malformed
// bytes are skipped and never count as letters (fail-open per byte).
inline bool piece_contains_letter(const std::string& piece) noexcept {
    for (size_t i = 0; i < piece.size();) {
        const unsigned char c = static_cast<unsigned char>(piece[i]);
        if (c < 0x80) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t len = 0;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { ++i; continue; } // stray continuation byte: not a letter
        if (i + len > piece.size()) break; // truncated sequence at piece end
        bool ok = true;
        for (size_t j = 1; j < len; ++j) {
            const unsigned char cc = static_cast<unsigned char>(piece[i + j]);
            if ((cc & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { ++i; continue; }
        // Reject overlong forms, surrogates and out-of-range code points.
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
            (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
            (cp >= 0xD800 && cp <= 0xDFFF)) {
            ++i;
            continue;
        }
        if (is_unicode_letter_cp(cp)) return true;
        i += len;
    }
    return false;
}

// B1 (Opus Window #1, Scope 3) + B-3.1a/b/c (Opus Window #1 re-audit P2)
// + Audit2b re-audit P1 (raw-token-id repeat detection; digit normalization
// reverted):
// content-phase anti-loop guard with UNION window-coverage semantics.
// Replaces the old "trailing 24-gram repeated 4x anywhere in the window"
// rule, which cut valid structured output (zero matrices, identical JSON rows,
// Markdown tables, boilerplate test functions) once 1024 content tokens elapsed,
// and the first window-coverage version whose metric took the MAX coverage of a
// SINGLE n-gram (~24/P for repeat period P), which missed longer-period loops
// (P=33 -> 73%, P=100 -> 26%, P=256 -> 9% -> never stopped).
//
// Exact stop rule, evaluated at check points (callers gate the every-kCheckEvery
// content-token cadence):
//  1. Tool-call latch: once a tool-call start marker was observed in the content
//     stream, the guard is suspended for the rest of the generation (never cut
//     inside a tool call). One-way, fail-open latch.
//  2. Warm-up: fewer than kMinTokensWarmup content tokens -> never stop.
//  3. Cue/notice prong: any known cue/notice fragment occurring >= kMinRepeats
//     times in the recent content text stops immediately once the window is
//     saturated (no coverage or streak requirement). The scanned text is the
//     guard's own bounded kCueNoticeTailCap (8 KiB) recent-content tail, fed
//     from every observed piece (B-3.1b: the old 2048-byte caller tail held
//     exactly 4 repeats of Studio's 265-byte STUDIO NOTICE, so one extra
//     sentence per cycle dropped the count below threshold and the echo loop
//     never stopped), plus any caller-passed text (max of both counts).
//  4. Coverage prong (B-3.1a + B-3.1c + B3): stop when the UNION window coverage
//     metric (below) is >= kCoveragePermille AND the window's natural-language
//     lexical density (letter-token ratio, below) is >= kMinLexicalPermille,
//     sustained for kConsecutiveChecks consecutive check points (~2048 tokens);
//     the streak resets whenever a check falls below either threshold. The
//     lexical-density gate exempts digit/punctuation-heavy structured output
//     (zero/identity matrices, JSON rows whose letter ratio stays below 300‰)
//     from the coverage prong while still cutting natural-language paragraph
//     loops of any period <= ~256 tokens. B3 (Opus Window #2 P2): the exemption
//     is NOT absolute — identical JSON rows with alphabetic keys at >= 300‰
//     letter ratio satisfy BOTH thresholds and are cut after the sustained
//     window (documented behavior, pinned by tests). B3 keeps counting Unicode
//     letters (Cyrillic, CJK, Hangul, kana, Latin-1, ...) toward the lexical
//     density, so non-ASCII paragraph loops are cut too. B3's digit-run
//     normalization was REVERTED (Audit2b re-audit of 3b62808, P1): repeat
//     detection uses RAW token ids, so digit-varying periodic content —
//     counter loops, training log lines, distinct SQL inserts, sentences with
//     varying figures — is NOT cut (normalization had made rows that differ
//     only in numbers hash identically, cutting valid output at ~row 115-176).
//     A missed counter loop is acceptable; a false cut of valid output is not.
//
// Union window coverage metric (deterministic, O(window), zero-allocation):
// over the sliding window of the last kWindowCap content tokens, hash every
// kNGramLen-token n-gram (FNV-1a, ThinkLoopDetector::hash_ngram) of the ring's
// RAW token ids as pushed by observe() (Audit2b re-audit P1: the B3 digit
// normalization — mapping every digit-containing piece to a placeholder id
// with digit runs collapsed to '#' — was reverted because it made rows that
// differ only in numbers read as exact repeats and cut valid output).
// Digit-varying periodic content (counters, logs, SQL inserts, figures)
// therefore keeps all-distinct ids, no n-gram repeats, and is NOT cut.
// For each distinct n-gram hash occurring >= kMinRepeats times, mark every
// window token position covered by ANY of its occurrence spans; the metric is
// the fraction of window tokens covered by the union over ALL such repeated
// n-grams, in permille of the window size. For a pure period-P loop every
// position is covered whenever P <= ~kWindowCap/kMinRepeats (256 for 1024/4),
// so periods 8..256 all read ~1000‰ (the old single-n-gram max read only
// ~24/P); the coverage collapses for P > ~256, exactly recovering the period range the
// original trailing-n-gram rule caught. The metric never consults prompt
// n-grams, so the old prompt-quote raise bypass (raise=false) is inherent:
// echoed prompt text can never desensitize the guard. (64-bit FNV-1a hash
// collisions are neglected; probability ~1e-19 per pair.)
// PR 1: Preserve [AVAILABLE_TOOLS] in prompt encoding & effort-key hashing when
// tool_choice == "none" so multi-turn KV-cache prefixes stay 100% bit-identical
// (zero cache bust), while eff_tools stays empty for generation & tool parsing.
inline const nlohmann::json& prompt_tools_for_cache(const nlohmann::json& tools) noexcept {
    return tools;
}

inline nlohmann::json active_tools_for_generation(
    const nlohmann::json& tools, const ToolChoiceSpec& tc_spec)
{
    return (tc_spec.mode == ToolChoiceMode::None) ? nlohmann::json::array() : tools;
}

// PR 1 (Opus P1): On no-tool turns (!has_tools) in the post-think content phase
// (!in_think), treat the [ARGS] special token as an immediate stop token so a model
// whose [TOOL_CALLS] token is hard-banned cannot leak "tool_name[ARGS]{...}" as text.
// Never stops while inside [THINK].
inline bool should_stop_on_args_token(
    bool has_tools, bool in_think, int64_t tok_id, int64_t args_id) noexcept
{
    return !has_tools && !in_think && args_id >= 0 && tok_id == args_id;
}

// Shared balanced JSON object/array scanner (reused by Mistral5ToolCallStreamParser
// and ToolCallFloodGuard). Returns exclusive end index or std::string::npos.
inline size_t find_balanced_json_end(std::string_view s, size_t start, size_t& out_json_start) noexcept {
    size_t i = start;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    if (i >= s.size() || (s[i] != '{' && s[i] != '[')) return std::string::npos;
    out_json_start = i;
    const char open_ch = s[i];
    const char close_ch = (open_ch == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    bool escape = false;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == open_ch) ++depth;
        else if (c == close_ch) {
            --depth;
            if (depth == 0) return i + 1;
        }
    }
    return std::string::npos;
}

// PR 2: Env flag resolvers for [TOOL_CALLS] flood guard.
inline int resolve_max_tool_calls_per_turn_from_env() noexcept {
    const char* s = hf::env::get("NEFON_MAX_TOOL_CALLS_PER_TURN");
    if (!s || !s[0]) return 16;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return 16;
    return static_cast<int>(std::clamp<long>(v, 1L, 64L));
}

inline int resolve_max_identical_tool_calls_from_env() noexcept {
    const char* s = hf::env::get("NEFON_MAX_IDENTICAL_TOOL_CALLS");
    if (!s || !s[0]) return 3;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return 3;
    return static_cast<int>(std::clamp<long>(v, 2L, 16L));
}

bool is_valid_tool_call_name(std::string_view name, const nlohmann::json* tools = nullptr);
void parse_mistral5_response(const std::string& raw, std::string& reasoning, std::string& clean,
                             nlohmann::json& calls, const std::string& prefix,
                             const nlohmann::json* tools);

// PR 2: Lightweight streaming [TOOL_CALLS] flood & duplicate guard.
// Invoked in run_generation::emit_one AFTER on_token so the closing '}' of the
// last valid call still reaches SSE cleanly (never aborts with HTTP 503).
// Canonicalizes JSON args via nlohmann::json (sorted keys, not ordered_json) and
// stops at the balanced close of the N-th identical call, M-th total call, or 1st
// call when allow_parallel == false. Empty-argument calls ("[TOOL_CALLS]name" with
// no "[ARGS]{...}") are counted when the next "[TOOL_CALLS]" arrives.
struct ToolCallFloodGuard {
    enum class StopReason : uint8_t {
        None = 0,
        Identical,
        Cap,
        NonParallel,
    };

    const nlohmann::json* allowed_tools = nullptr;
    int max_total_calls = 16;
    int max_identical_calls = 3;
    bool allow_parallel = true;

    std::string buf;
    bool in_call = false;
    int total_calls = 0;
    std::unordered_map<std::string, int> identical_counts;
    StopReason stop_reason = StopReason::None;
    std::string trigger_tool_name;

    static const char* reason_name(StopReason r) noexcept {
        switch (r) {
            case StopReason::Identical:   return "tool_flood:identical";
            case StopReason::Cap:         return "tool_flood:cap";
            case StopReason::NonParallel: return "tool_flood:nonparallel";
            case StopReason::None:
            default:                      return "";
        }
    }

    static std::string canonical_key(std::string_view name, std::string_view args_slice) {
        const std::string n = trim_ascii_ws(std::string(name));
        const std::string a = trim_ascii_ws(std::string(args_slice));
        if (a.empty()) {
            return n + '\0' + "{}";
        }
        try {
            auto parsed = nlohmann::json::parse(a);
            return n + '\0' + parsed.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        } catch (...) {
            return n + '\0' + a;
        }
    }

    void configure(int max_total, int max_identical, bool parallel) noexcept {
        max_total_calls = std::clamp(max_total, 1, 64);
        max_identical_calls = std::clamp(max_identical, 2, 16);
        allow_parallel = parallel;
    }

    void reset() {
        buf.clear();
        in_call = false;
        total_calls = 0;
        identical_counts.clear();
        stop_reason = StopReason::None;
        trigger_tool_name.clear();
    }

    void seed_prefix(std::string_view forced_prefix) {
        if (!forced_prefix.empty()) {
            (void)observe(forced_prefix);
        }
    }

    StopReason observe(std::string_view piece) {
        if (stop_reason != StopReason::None || piece.empty()) return stop_reason;
        static constexpr std::string_view kTc = "[TOOL_CALLS]";
        static constexpr std::string_view kArgs = "[ARGS]";

        buf.append(piece.data(), piece.size());

        auto record_completed = [&](std::string_view fn_raw, std::string_view args_raw) -> StopReason {
            if (!is_valid_tool_call_name(fn_raw, allowed_tools)) return StopReason::None;
            const std::string fn(fn_raw);
            ++total_calls;
            const std::string key = canonical_key(fn, args_raw);
            const int cnt = ++identical_counts[key];
            if (!allow_parallel && total_calls >= 1) {
                stop_reason = StopReason::NonParallel;
                trigger_tool_name = fn;
                return stop_reason;
            }
            if (cnt >= max_identical_calls) {
                stop_reason = StopReason::Identical;
                trigger_tool_name = fn;
                return stop_reason;
            }
            if (total_calls >= max_total_calls) {
                stop_reason = StopReason::Cap;
                trigger_tool_name = fn;
                return stop_reason;
            }
            return StopReason::None;
        };

        while (!buf.empty()) {
            if (!in_call) {
                const size_t pos = buf.find(kTc);
                if (pos != std::string::npos) {
                    buf.erase(0, pos);
                    in_call = true;
                    continue;
                }
                size_t keep = 0;
                for (size_t k = std::min(kTc.size() - 1, buf.size()); k >= 1; --k) {
                    if (buf.compare(buf.size() - k, k, kTc.data(), k) == 0) {
                        keep = k;
                        break;
                    }
                }
                if (keep > 0) {
                    buf.erase(0, buf.size() - keep);
                } else {
                    buf.clear();
                }
                break;
            }

            // in_call: buf starts with "[TOOL_CALLS]"
            const size_t next_tc_early = buf.find(kTc, kTc.size());
            const size_t args_pos = buf.find(kArgs, kTc.size());
            if (next_tc_early != std::string::npos &&
                (args_pos == std::string::npos || next_tc_early < args_pos)) {
                // Empty-argument call ("[TOOL_CALLS]name" with no [ARGS]) closed by next [TOOL_CALLS].
                const std::string fn(buf.data() + kTc.size(), next_tc_early - kTc.size());
                buf.erase(0, next_tc_early);
                if (record_completed(fn, "{}") != StopReason::None) return stop_reason;
                continue;
            }
            if (args_pos == std::string::npos) {
                break;
            }

            const size_t after_args = args_pos + kArgs.size();
            size_t json_start = 0;
            const size_t json_end = find_balanced_json_end(buf, after_args, json_start);
            if (json_end == std::string::npos) {
                const size_t next_tc = buf.find(kTc, after_args);
                if (next_tc != std::string::npos) {
                    const std::string tail = trim_ascii_ws(buf.substr(after_args, next_tc - after_args));
                    if (tail.empty()) {
                        const std::string fn(buf.data() + kTc.size(), args_pos - kTc.size());
                        buf.erase(0, next_tc);
                        if (record_completed(fn, "{}") != StopReason::None) return stop_reason;
                        continue;
                    }
                    // P2-1: malformed / non-JSON / unterminated args. Count the call with its raw
                    // args and resync at the next [TOOL_CALLS] marker, so one broken call can
                    // never leave the state machine stuck (it used to swallow every later call).
                    const std::string fn(buf.data() + kTc.size(), args_pos - kTc.size());
                    const std::string args(buf.data() + after_args, next_tc - after_args);
                    buf.erase(0, next_tc);
                    if (record_completed(fn, args) != StopReason::None) return stop_reason;
                    continue;
                }
                break;
            }

            const std::string fn(buf.data() + kTc.size(), args_pos - kTc.size());
            const std::string args(buf.data() + json_start, json_end - json_start);
            buf.erase(0, json_end);
            in_call = false;
            if (record_completed(fn, args) != StopReason::None) return stop_reason;
        }
        return stop_reason;
    }
};

// PR 2: Incremental SSE parser for Mistral-5 [TOOL_CALLS]name[ARGS]{...} blocks.
// Promoted to header for direct CPU unit testing of streaming truncation & empty-arg rules.
class Mistral5ToolCallStreamParser {
public:
    Mistral5ToolCallStreamParser(const nlohmann::json& tools,
                                 std::string id_prefix,
                                 bool enabled,
                                 int max_tools = 0)
        : tools_(tools), id_prefix_(std::move(id_prefix)), enabled_(enabled), max_tools_(max_tools) {}

    template <typename EmitContentFn, typename EmitToolFn>
    void feed(const std::string& delta, EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        if (!enabled_) {
            if (!delta.empty()) on_content(delta);
            return;
        }
        if (reached_tool_cap()) return;

        static constexpr std::string_view kTc = "[TOOL_CALLS]";
        static constexpr std::string_view kArgs = "[ARGS]";
        buf_ += delta;

        while (!buf_.empty()) {
            if (reached_tool_cap()) {
                buf_.clear();
                in_call_ = false;
                break;
            }
            if (!in_call_) {
                size_t pos = buf_.find(kTc);
                if (pos != std::string::npos) {
                    if (pos > 0) on_content(buf_.substr(0, pos));
                    buf_.erase(0, pos);
                    in_call_ = true;
                    continue;
                }
                size_t safe = buf_.size();
                for (size_t k = std::min(kTc.size() - 1, buf_.size()); k >= 1; --k) {
                    if (buf_.compare(buf_.size() - k, k, kTc.data(), k) == 0) {
                        safe = buf_.size() - k;
                        break;
                    }
                }
                if (safe > 0) {
                    on_content(buf_.substr(0, safe));
                    buf_.erase(0, safe);
                }
                break;
            }

            // in_call_: buf_ starts with "[TOOL_CALLS]"
            const size_t next_tc_early = buf_.find(kTc, kTc.size());
            size_t args_pos = buf_.find(kArgs, kTc.size());
            if (next_tc_early != std::string::npos &&
                (args_pos == std::string::npos || next_tc_early < args_pos)) {
                const auto name = std::string_view(buf_).substr(kTc.size(), next_tc_early - kTc.size());
                if (is_valid_tool_call_name(name, &tools_)) {
                    emit_parsed_block(buf_.substr(0, next_tc_early) + "</s>", on_content, on_tool);
                } else if (!name.empty()) {
                    on_content(std::string(name));
                }
                buf_.erase(0, next_tc_early);
                continue;
            }
            if (args_pos == std::string::npos) {
                // Release invalid prose immediately, retaining any split marker in the scanner.
                const auto tail = std::string_view(buf_).substr(kTc.size());
                const auto bracket = tail.find('[');
                if ((!tail.empty() && !is_valid_tool_call_name(tail.substr(0, bracket))) ||
                    (bracket != tail.npos && !kArgs.starts_with(tail.substr(bracket)) &&
                     !kTc.starts_with(tail.substr(bracket)))) {
                    buf_.erase(0, kTc.size());
                    in_call_ = false;
                    continue;
                }
                break;
            }

            const size_t after_args = args_pos + kArgs.size();
            size_t json_start = 0;
            size_t json_end = find_balanced_json_end(buf_, after_args, json_start);
            if (json_end == std::string::npos) {
                size_t next_tc = buf_.find(kTc, after_args);
                if (next_tc != std::string::npos) {
                    std::string tail = trim_ascii_ws(buf_.substr(after_args, next_tc - after_args));
                    if (tail.empty()) {
                        emit_parsed_block(buf_.substr(0, next_tc) + "</s>", on_content, on_tool);
                        buf_.erase(0, next_tc);
                        continue;
                    }
                }
                break;
            }

            std::string block = buf_.substr(0, json_end);
            buf_.erase(0, json_end);
            in_call_ = false;
            emit_parsed_block(block, on_content, on_tool);
        }
    }

    template <typename EmitContentFn, typename EmitToolFn>
    void finish(EmitContentFn&& on_content, EmitToolFn&& on_tool, bool clean_eos = false) {
        if (!enabled_ || buf_.empty() || reached_tool_cap()) {
            buf_.clear();
            in_call_ = false;
            return;
        }
        if (!in_call_) {
            on_content(buf_);
        } else if (clean_eos) {
            // Only an explicitly EOS-terminated zero-arg tool call may flush here;
            // truncated [TOOL_CALLS]... tails are dropped cleanly without leaking markup.
            emit_parsed_block(buf_ + "</s>", on_content, on_tool);
        }
        buf_.clear();
        in_call_ = false;
    }

    bool emitted_any_tool() const { return tool_idx_ > 0; }
    bool reached_tool_cap() const { return max_tools_ > 0 && tool_idx_ >= max_tools_; }
    bool is_buffering() const { return in_call_; }
    void discard_pending() {
        buf_.clear();
        in_call_ = false;
    }

private:
    template <typename EmitContentFn, typename EmitToolFn>
    void emit_parsed_block(const std::string& block, EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        std::string clean;
        nlohmann::json parsed;
        Mistral5StreamParser::parse_tool_calls(block, clean, parsed, tools_, id_prefix_);
        if (parsed.is_array() && !parsed.empty()) {
            for (auto& tc : parsed) {
                if (reached_tool_cap()) break;
                tc["index"] = tool_idx_;
                tc["id"] = id_prefix_ + std::to_string(tool_idx_ + 1);
                ++tool_idx_;
                on_tool(tc);
            }
        } else if (!clean.empty()) {
            on_content(clean);
        }
    }

    nlohmann::json tools_;
    std::string id_prefix_;
    bool enabled_ = true;
    int max_tools_ = 0;
    std::string buf_;
    bool in_call_ = false;
    int tool_idx_ = 0;
};

// PR 2 (Opus P0): Append valid Anthropic tool_use blocks from parsed OpenAI-shaped calls.
// Drops any call whose arguments fail to parse as a JSON object (never fabricates {}).
// Returns the number of valid tool_use blocks appended.
inline size_t append_anthropic_tool_use_blocks(
    const nlohmann::json& parsed_calls,
    nlohmann::json& out_blocks)
{
    size_t emitted = 0;
    if (!parsed_calls.is_array() || parsed_calls.empty()) return 0;
    for (const auto& tc : parsed_calls) {
        if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
        const std::string fn_name = tc["function"].value("name", "");
        if (fn_name.empty()) continue;
        nlohmann::json input_obj;
        bool args_ok = false;
        if (tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
            try {
                input_obj = nlohmann::json::parse(tc["function"]["arguments"].get<std::string>());
                args_ok = input_obj.is_object();
            } catch (...) {
                args_ok = false;
            }
        }
        if (!args_ok) continue;
        out_blocks.push_back({
            {"type", "tool_use"},
            {"id", tc.value("id", "toolu_1")},
            {"name", fn_name},
            {"input", std::move(input_obj)}
        });
        ++emitted;
    }
    return emitted;
}

// PR 3: Universal content-loop guard trigger categories.
enum class ContentLoopTrigger : uint8_t {
    None = 0,
    CueNoticeEcho,
    Exact,
    HeadingOrdinal,
    InlineOrdinal,
    PromptEcho,
    WsNormalized,
    MutatedSuffix,
};

inline const char* content_loop_trigger_suffix(ContentLoopTrigger t) noexcept {
    switch (t) {
        case ContentLoopTrigger::CueNoticeEcho:  return "cue_echo";
        case ContentLoopTrigger::Exact:          return "exact";
        case ContentLoopTrigger::HeadingOrdinal: return "heading_ordinal";
        case ContentLoopTrigger::InlineOrdinal:  return "inline_ordinal";
        case ContentLoopTrigger::PromptEcho:     return "prompt_echo";
        case ContentLoopTrigger::WsNormalized:   return "ws_norm";
        case ContentLoopTrigger::MutatedSuffix:  return "mutated_suffix";
        case ContentLoopTrigger::None:
        default:                                 return "";
    }
}

inline const char* content_loop_trigger_reason(ContentLoopTrigger t) noexcept {
    switch (t) {
        case ContentLoopTrigger::CueNoticeEcho:  return "content_loop:cue_echo";
        case ContentLoopTrigger::Exact:          return "content_loop:exact";
        case ContentLoopTrigger::HeadingOrdinal: return "content_loop:heading_ordinal";
        case ContentLoopTrigger::InlineOrdinal:  return "content_loop:inline_ordinal";
        case ContentLoopTrigger::PromptEcho:     return "content_loop:prompt_echo";
        case ContentLoopTrigger::WsNormalized:   return "content_loop:ws_norm";
        case ContentLoopTrigger::MutatedSuffix:  return "content_loop:mutated_suffix";
        case ContentLoopTrigger::None:
        default:                                 return "";
    }
}

// Extract text of the last role=="user" message from OpenAI-shaped messages array.
inline std::string extract_last_user_message_text(const nlohmann::json& messages) {
    if (!messages.is_array()) return {};
    for (size_t i = messages.size(); i-- > 0;) {
        const auto& m = messages[i];
        if (!m.is_object() || m.value("role", "") != "user") continue;
        const auto cit = m.find("content");
        if (cit == m.end() || cit->is_null()) return {};
        if (cit->is_string()) return cit->get<std::string>();
        if (cit->is_array()) {
            std::string acc;
            for (const auto& part : *cit) {
                if (part.is_string()) {
                    acc += part.get<std::string>();
                } else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                    acc += part["text"].get<std::string>();
                }
            }
            return acc;
        }
        return cit->dump();
    }
    return {};
}

// PR 3 Prong 3: Detect explicit copy/rewrite/translate intent in the last user message
// so legitimate long rewrites/copies (e.g. a 2K-token file rewrite) are never hard-stopped
// by condition (c) of the verbatim prompt-echo guard.
inline bool user_prompt_has_copy_intent(std::string_view user_text) noexcept {
    if (user_text.empty()) return false;
    auto is_ascii_alnum = [](unsigned char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    auto contains_word_ci = [&](std::string_view word) noexcept -> bool {
        if (word.empty() || user_text.size() < word.size()) return false;
        for (size_t i = 0; i + word.size() <= user_text.size(); ++i) {
            bool eq = true;
            for (size_t j = 0; j < word.size(); ++j) {
                const unsigned char a = static_cast<unsigned char>(user_text[i + j]);
                const unsigned char b = static_cast<unsigned char>(word[j]);
                if (std::tolower(a) != std::tolower(b)) { eq = false; break; }
            }
            if (!eq) continue;
            const bool left_ok = (i == 0) || !is_ascii_alnum(static_cast<unsigned char>(user_text[i - 1]));
            const bool right_ok = (i + word.size() == user_text.size()) ||
                                  !is_ascii_alnum(static_cast<unsigned char>(user_text[i + word.size()]));
            if (left_ok && right_ok) return true;
        }
        return false;
    };
    auto contains_sub_ci = [&](std::string_view needle) noexcept -> bool {
        if (needle.empty() || user_text.size() < needle.size()) return false;
        for (size_t i = 0; i + needle.size() <= user_text.size(); ++i) {
            bool eq = true;
            for (size_t j = 0; j < needle.size(); ++j) {
                const unsigned char a = static_cast<unsigned char>(user_text[i + j]);
                const unsigned char b = static_cast<unsigned char>(needle[j]);
                if (std::tolower(a) != std::tolower(b)) { eq = false; break; }
            }
            if (eq) return true;
        }
        return false;
    };

    // English word-boundary cues (prevents false matches like "prefix"/"copyright")
    static constexpr std::string_view kWordCues[] = {
        "quote", "repeat", "rewrite", "translate", "fix", "copy", "verbatim",
        "reproduce", "refactor",
    };
    for (const auto w : kWordCues) {
        if (contains_word_ci(w)) return true;
    }

    // German stem cues (both UTF-8 umlaut and ASCII transliteration)
    static constexpr std::string_view kGermanSubCues[] = {
        "wiederhole",
        "\xC3\xBC""bersetze", // übersetze
        "\xC3\x9C""bersetze", // Übersetze
        "uebersetze",
        "umschreib",
        "korrigier",
        "wortw\xC3\xB6rtlich", // wortwörtlich
        "wortwoertlich",
    };
    for (const auto g : kGermanSubCues) {
        if (contains_sub_ci(g)) return true;
    }

    // German "gib ... wieder" within a 96-byte window
    for (size_t i = 0; i + 3 <= user_text.size(); ++i) {
        const unsigned char c0 = static_cast<unsigned char>(user_text[i]);
        const unsigned char c1 = static_cast<unsigned char>(user_text[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(user_text[i + 2]);
        if (std::tolower(c0) == 'g' && std::tolower(c1) == 'i' && std::tolower(c2) == 'b') {
            const bool left_ok = (i == 0) || !is_ascii_alnum(static_cast<unsigned char>(user_text[i - 1]));
            const bool right_ok = (i + 3 == user_text.size()) || !is_ascii_alnum(static_cast<unsigned char>(user_text[i + 3]));
            if (!left_ok || !right_ok) continue;
            const size_t win_end = std::min(user_text.size(), i + 96);
            const std::string_view win = user_text.substr(i + 3, win_end - (i + 3));
            for (size_t k = 0; k + 6 <= win.size(); ++k) {
                static constexpr char kWieder[] = "wieder";
                bool eq = true;
                for (size_t j = 0; j < 6; ++j) {
                    if (std::tolower(static_cast<unsigned char>(win[k + j])) != kWieder[j]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) return true;
            }
        }
    }
    return false;
}

//
// Lexical density metric: fraction of window tokens whose decoded piece
// contains at least one letter — ASCII a-z/A-Z or a Unicode letter per
// piece_contains_letter (Latin-1, Greek, Cyrillic, Hebrew/Arabic/Armenian,
// kana, CJK, Hangul; B3) — in permille. Fed from the
// same pieces as the token ring (observe()), so it stays aligned with the
// coverage window; tokens pushed without text count as non-alphabetic.
//
// PR 3 (W5-LoopFix / Opus 5.6 High): universal content-phase anti-loop guard
// covering ALL effort tiers (none/low/high/max/persist, disabled when a
// response_format grammar is active) with three orthogonal prongs:
//   - Prong 1 (exact repeats): raw token ids, kWindowCap=2048 (periods <=512),
//     member 4096-slot hash table (zero per-check alloc), >=990‰ union coverage
//     AND >=300‰ lexical density sustained for 32 checks.
//   - Prong 2 (heading ordinal): separate 4096-entry digit-stripped skeleton
//     ring catching periodic Markdown heading counter loops (#### 14..133,
//     lag P in [48, 512], >=6 cycles, exactly 1 numeric run varying by +1/cycle
//     on ^#{1,6}\s, >=48 contiguous non-digit tokens/cycle, >=300‰ lexical,
//     not in code fence or table row).
//   - Prong 3 (prompt echo): >=256 contiguous prompt tokens sets telemetry-only
//     prompt_echo_warn; hard-stops ONLY on (a) role/message boundary crossing,
//     (b) second emission of same >=256-token span, or (c) full last-user echo
//     starting within first 32 content tokens covering >=max(1024, 90% of msg)
//     outside a code fence with no copy intent.
struct PersistentContentLoopGuard {
    static constexpr int kWindowCap = 2048;
    static constexpr int kHashTableSlots = 4096;
    static constexpr int kNGramLen = 24;
    static constexpr int kMinRepeats = 4;
    static constexpr int kMinTokensWarmup = 1024;
    static constexpr int kCheckEvery = 64;
    static constexpr int kFastCheckEvery = 8;
    static constexpr int kCoveragePermille = 990; // 99.0% union coverage
    static constexpr int kConsecutiveChecks = 32; // ~2048 sustained tokens
    // B-3.1c + B3: minimum letter-token ratio for the coverage prong (0.30).
    static constexpr int kMinLexicalPermille = 300;
    // Prong 1b (fast exact short/medium-period & digit-cycle tail loop detector, opt-in for [THINK])
    static constexpr int kFastShortLoopMinPeriod = 1;
    static constexpr int kFastShortLoopMaxPeriod = 128;
    static constexpr int kFastDigitLoopMaxPeriod = 8;
    static constexpr int kFastDigitLoopMinWindow = 128;
    static constexpr int kFastDigitPermille = 800;
    // Prong 1c (fast sliding 16-gram frequency guard for paraphrased [THINK] loops, opt-in)
    static constexpr int kFastNGramWindow = 1024;
    static constexpr int kFastNGramMinWindow = 96;
    static constexpr int kFastNGramLen = 16;
    static constexpr int kFastNGramMinAlpha = 5; // >= 5/16 = 312‰ >= 300‰ lexical density
    static constexpr int kFastNGramMinRepeats = 5;
    static constexpr int kFastNGramDigitVariedMinRepeats = 8;
    static constexpr int kFastNGramTableSlots = 2048;
    static constexpr uint8_t kFastNgFlagHasGapFp = 1u << 0;
    static constexpr uint8_t kFastNgFlagDigitVaried = 1u << 1;
    // B-3.1b: bounded recent-content text tail feeding the cue/notice prong.
    static constexpr size_t kCueNoticeTailCap = 8192;
    static constexpr size_t kMaxMarkerLen = 12; // "[TOOL_CALLS]" / "</parameter>"

    // Prong 2 (heading-ordinal template loop) constants
    static constexpr int kHeadingRingCap = 4096;
    static constexpr int kHeadingNumRunCap = 2048;
    static constexpr int kHeadingMinPeriod = 48;
    static constexpr int kHeadingMaxPeriod = 512;
    static constexpr int kHeadingMinCycles = 6;
    static constexpr int kHeadingMinNonDigitRun = 48;

    // Prong 2b (short inline-ordinal template loop) constants
    static constexpr int kInlineOrdinalMinPeriod = 2;
    static constexpr int kInlineOrdinalMaxPeriod = 32;
    static constexpr int kInlineOrdinalMinCycles = 8;

    // Prong 4 (W106 T12): zero-alloc whitespace-normalized repeating-cycle detector
    static constexpr int kWsNormRingCap = 4096;
    static constexpr int kWsNormMinPeriod = 24;
    static constexpr int kWsNormMaxPeriod = 512;
    static constexpr int kWsNormMinCycles = 8;
    static constexpr int kWsNormCheckEvery = 16;

    // Prong 5 (W109 Opus): mutated-suffix runaway breaker (NEFON_CONTENT_LOOP_MUTATED_SUFFIX).
    //  5a: any 1..3-token lexical motif repeating >= 16 consecutive times (".hip.hip.hip...").
    //  5b: over the last <= 1024 content tokens (after >= 512 in this turn), lexical 4-gram
    //      diversity unique/total < 8% (outer clause mutates, so exact-period prongs miss it).
    static constexpr int kMsRingCap = 1024;            // power of two
    static constexpr int kMsMaxPeriod = 8;
    static constexpr int kMsMinRepeats = 16;
    static constexpr int kMsToolDelimMinRepeats = 32;  // W124-C2: inline regex/delim runaway (e.g. |K4V2 x32 in tool_call)
    static constexpr int kMsDivMinTokens = 512;
    static constexpr int kMsDivCheckEvery = 32;
    static constexpr int kMsDivMinCounted = 256;
    static constexpr int kMsDivMaxUniquePermille = 80; // < 0.08
    static constexpr uint8_t kMsFlagLetter  = 1u << 0; // piece has an ASCII letter
    static constexpr uint8_t kMsFlagSep     = 1u << 1; // piece has ',' ';' '|' or newline
    static constexpr uint8_t kMsFlagHardSep = 1u << 2; // piece has ',' whitespace or newline (tables/JSON/CSV/lines)

    // Prong 3 (prompt echo) constants
    static constexpr size_t kPromptEchoWarnTokens = 256;
    static constexpr size_t kPromptEchoFullMinTokens = 1024;
    static constexpr size_t kPromptEchoAnchorLen = 16;
    static constexpr size_t kPromptEchoAnchorStride = 16;
    static constexpr size_t kPromptEchoMaxSeedTokens = 65536;
    static constexpr int64_t kPromptEchoStartMaxContentTok = 32;

    static constexpr uint8_t kSkelFlagLetter = 1u << 0;
    static constexpr uint8_t kSkelFlagFence  = 1u << 1;
    static constexpr uint8_t kSkelFlagTable  = 1u << 2;

    struct SkelEntry {
        int64_t id = 0;
        uint8_t flags = 0;
    };

    struct NumRunEntry {
        uint64_t skel_pos = 0;
        uint64_t val = 0;
        bool on_heading = false;
        bool in_fence = false;
        bool in_table = false;
    };

    struct EchoCursor {
        size_t start_prompt_idx = 0;
        size_t next_prompt_idx = 0;
        size_t matched_len = 0;
        int64_t start_content_tok = 0;
        bool ever_in_fence = false;
        bool crossed_boundary = false;
        uint32_t cursor_id = 0;
    };

    struct EchoSpan {
        size_t prompt_start = 0;   // prompt range [prompt_start, prompt_end) copied by the cursor
        size_t prompt_end = 0;
        int64_t out_start = 0;     // output range [out_start, out_end) that holds that copy
        int64_t out_end = 0;
        uint32_t cursor_id = 0;
    };
    // Prong 1 state (raw token ring + member hash table, zero per-check heap alloc)
    std::array<int64_t, kWindowCap> ring{};
    std::array<uint8_t, kWindowCap> alpha_ring{};
    std::array<uint8_t, kWindowCap> digit_ring_{};
    std::array<uint8_t, kWindowCap> fence_or_table_ring_{};
    mutable std::vector<uint64_t> cov_keys_;
    mutable std::vector<uint16_t> cov_counts_;
    mutable std::vector<uint64_t> fast_ng_keys_;
    mutable std::vector<uint16_t> fast_ng_counts_;
    mutable std::vector<uint16_t> fast_ng_last_pos_;
    mutable std::vector<uint64_t> fast_ng_gap_fp_;
    mutable std::vector<uint8_t> fast_ng_flags_;
    int head = 0;
    int count = 0;
    int64_t tokens_seen = 0;
    int64_t last_checked_tokens = 0;
    int coverage_streak = 0;
    bool allow_tool_call_latch = true; // set to `has_tools` in run_generation
    bool inline_ordinal_enabled = false; // opt-in (enabled for think_loop_guard inside [THINK]; keeps content-phase SQL/JSON/counter loops protected)
    bool fast_short_loop_enabled = false; // opt-in (enabled ONLY for think_loop_guard inside [THINK]; keeps content-phase behavior unchanged)
    bool ws_norm_enabled = false; // opt-in on struct (enabled in server answer/tool-call paths via NEFON_CONTENT_LOOP_WS_NORM, default 1)
    bool mutated_suffix_enabled = false; // opt-in on struct (server: NEFON_CONTENT_LOOP_MUTATED_SUFFIX, default 1)
    bool tool_call_active = false;
    std::string marker_probe;
    std::string cue_notice_tail;
    ContentLoopTrigger last_trigger = ContentLoopTrigger::None;

    // Prong 4 state (zero-alloc bounded 4096-byte whitespace-normalized ring)
    std::array<char, kWsNormRingCap> ws_norm_ring_{};
    int ws_norm_head_ = 0;
    int ws_norm_count_ = 0;
    int ws_norm_since_check_ = 0;
    bool ws_norm_pending_space_ = false;
    bool ws_norm_at_bol_ = true;
    mutable bool ws_norm_hard_stop_ = false;
    mutable int ws_norm_period_ = 0;

    // Prong 5 state (fixed-size rings, zero heap allocation)
    std::array<int64_t, kMsRingCap> ms_tok_{};
    std::array<uint8_t, kMsRingCap> ms_flags_{};
    std::array<char, kMsRingCap> ms_single_ch_{}; // c if piece == c repeated (c != 0), else 0
    mutable std::array<uint64_t, kMsRingCap> ms_hash_scratch_{};
    int ms_head_ = 0;
    int ms_count_ = 0;
    int64_t ms_seen_ = 0;
    std::array<int, kMsMaxPeriod + 1> ms_run_{};
    bool ms_hard_stop_ = false;
    int ms_kind_ = 0;           // 1 = short-motif streak, 2 = 4-gram diversity
    int ms_period_ = 0;         // motif period in tokens (kind 1)
    int ms_repeats_ = 0;        // motif repeats (kind 1)
    mutable int ms_div_permille_ = -1;  // last diversity sample (unique/total * 1000), -1 = none

    // Prong 2 state (separate 4096-entry digit-stripped skeleton ring + numeric runs,
    // lazily sized once to keep stack footprint tiny with zero per-check heap alloc)
    std::vector<SkelEntry> skel_ring_;
    mutable std::vector<SkelEntry> skel_lin_;
    int skel_head_ = 0;
    int skel_count_ = 0;
    uint64_t skel_total_ = 0;

    std::vector<NumRunEntry> num_runs_;
    mutable std::vector<NumRunEntry> nr_lin_;
    int num_run_head_ = 0;
    int num_run_count_ = 0;

    bool in_code_fence_ = false;
    bool line_toggled_fence_ = false;
    std::string cur_line_prefix_; // first <= 24 bytes of current line
    bool in_num_run_ = false;
    uint64_t cur_num_skel_pos_ = 0;
    uint64_t cur_num_val_ = 0;
    int cur_num_digits_ = 0;
    bool cur_num_on_heading_ = false;
    bool cur_num_in_fence_ = false;
    bool cur_num_in_table_ = false;

    // Prong 3 state (prompt echo telemetry & strict hard-stop tracker)
    std::vector<int64_t> echo_prompt_toks_;
    std::vector<size_t> echo_boundaries_; // sorted token offsets where message/role changes
    size_t echo_last_user_start_ = 0;
    size_t echo_last_user_end_ = 0;
    bool echo_copy_intent_ = false;
    std::unordered_map<uint64_t, std::vector<size_t>> echo_anchors_;
    std::vector<EchoCursor> echo_cursors_;
    std::vector<EchoSpan> echo_spans_;
    uint32_t echo_next_cursor_id_ = 1;
    bool prompt_echo_warn_ = false;
    bool prompt_echo_hard_stop_ = false;

    void reset() noexcept {
        head = 0;
        count = 0;
        tokens_seen = 0;
        last_checked_tokens = 0;
        coverage_streak = 0;
        tool_call_active = false;
        marker_probe.clear();
        alpha_ring.fill(0);
        digit_ring_.fill(0);
        fence_or_table_ring_.fill(0);
        cue_notice_tail.clear();
        last_trigger = ContentLoopTrigger::None;
        ws_norm_head_ = 0;
        ws_norm_count_ = 0;
        ws_norm_since_check_ = 0;
        ws_norm_pending_space_ = false;
        ws_norm_at_bol_ = true;
        ws_norm_hard_stop_ = false;
        ws_norm_period_ = 0;
        ms_head_ = 0;
        ms_count_ = 0;
        ms_seen_ = 0;
        ms_run_.fill(0);
        ms_hard_stop_ = false;
        ms_kind_ = 0;
        ms_period_ = 0;
        ms_repeats_ = 0;
        ms_div_permille_ = -1;

        skel_head_ = 0;
        skel_count_ = 0;
        skel_total_ = 0;
        num_run_head_ = 0;
        num_run_count_ = 0;
        in_code_fence_ = false;
        line_toggled_fence_ = false;
        cur_line_prefix_.clear();
        in_num_run_ = false;
        cur_num_skel_pos_ = 0;
        cur_num_val_ = 0;
        cur_num_digits_ = 0;
        cur_num_on_heading_ = false;
        cur_num_in_fence_ = false;
        cur_num_in_table_ = false;

        echo_prompt_toks_.clear();
        echo_boundaries_.clear();
        echo_last_user_start_ = 0;
        echo_last_user_end_ = 0;
        echo_copy_intent_ = false;
        echo_anchors_.clear();
        echo_cursors_.clear();
        echo_spans_.clear();
        echo_next_cursor_id_ = 1;
        prompt_echo_warn_ = false;
        prompt_echo_hard_stop_ = false;
    }

    // Seed Prong 3 with prompt token IDs, sorted message/role boundary indices,
    // last user message span [last_user_start, last_user_end), and last user text.
    void seed_prompt_echo(
        const int64_t* prompt_toks,
        size_t n,
        const std::vector<size_t>& msg_boundaries,
        size_t last_user_start,
        size_t last_user_end,
        std::string_view last_user_text = {})
    {
        echo_prompt_toks_.clear();
        echo_boundaries_.clear();
        echo_anchors_.clear();
        echo_cursors_.clear();
        echo_spans_.clear();
        echo_next_cursor_id_ = 1;
        prompt_echo_warn_ = false;
        prompt_echo_hard_stop_ = false;
        echo_last_user_start_ = 0;
        echo_last_user_end_ = 0;
        echo_copy_intent_ = user_prompt_has_copy_intent(last_user_text);

        if (!prompt_toks || n < kPromptEchoAnchorLen) return;
        const size_t offset = (n > kPromptEchoMaxSeedTokens) ? (n - kPromptEchoMaxSeedTokens) : 0;
        const size_t len = n - offset;
        echo_prompt_toks_.assign(prompt_toks + offset, prompt_toks + n);

        echo_boundaries_.reserve(msg_boundaries.size());
        for (size_t b : msg_boundaries) {
            if (b > offset && b < n) {
                echo_boundaries_.push_back(b - offset);
            }
        }
        std::sort(echo_boundaries_.begin(), echo_boundaries_.end());
        echo_boundaries_.erase(std::unique(echo_boundaries_.begin(), echo_boundaries_.end()),
                               echo_boundaries_.end());

        if (last_user_end > last_user_start && last_user_end <= n && last_user_start >= offset) {
            echo_last_user_start_ = last_user_start - offset;
            echo_last_user_end_ = last_user_end - offset;
        }

        const size_t num_anchors = (len >= kPromptEchoAnchorLen)
            ? ((len - kPromptEchoAnchorLen) / kPromptEchoAnchorStride + 1)
            : 0;
        echo_anchors_.reserve(num_anchors);
        for (size_t p = 0; p + kPromptEchoAnchorLen <= len; p += kPromptEchoAnchorStride) {
            const uint64_t h = ThinkLoopDetector::hash_ngram(
                echo_prompt_toks_.data() + p, static_cast<int>(kPromptEchoAnchorLen));
            auto& vec = echo_anchors_[h];
            if (vec.size() < 8) {
                vec.push_back(p);
            }
        }
    }

    // Convenience helper to extract message/role boundaries & last user span directly
    // from rendered Mistral-5 prompt_ids using special delimiter token IDs.
    void seed_prompt_echo_from_mistral_prompt(
        const std::vector<int64_t>& prompt_ids,
        const TekkenTokenizer& tok,
        std::string_view last_user_text)
    {
        if (prompt_ids.size() < kPromptEchoAnchorLen) return;
        const int64_t inst_o = tok.inst_open_id();
        const int64_t inst_c = tok.inst_close_id();
        const int64_t sys_o  = tok.system_prompt_open_id();
        const int64_t sys_c  = tok.system_prompt_close_id();
        const int64_t tr_o   = tok.tool_results_open_id();
        const int64_t tr_c   = tok.tool_results_close_id();
        const int64_t at_o   = tok.available_tools_open_id();
        const int64_t at_c   = tok.available_tools_close_id();
        const int64_t ms_o   = tok.model_settings_open_id();
        const int64_t ms_c   = tok.model_settings_close_id();
        const int64_t eos_id = tok.eos_token_id();

        std::vector<size_t> boundaries;
        size_t last_u_start = 0;
        size_t last_u_end = 0;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const int64_t id = prompt_ids[i];
            const bool is_delim =
                (inst_o >= 0 && id == inst_o) || (inst_c >= 0 && id == inst_c) ||
                (sys_o >= 0 && id == sys_o)   || (sys_c >= 0 && id == sys_c)   ||
                (tr_o >= 0 && id == tr_o)     || (tr_c >= 0 && id == tr_c)     ||
                (at_o >= 0 && id == at_o)     || (at_c >= 0 && id == at_c)     ||
                (ms_o >= 0 && id == ms_o)     || (ms_c >= 0 && id == ms_c)     ||
                (eos_id >= 0 && id == eos_id);
            if (is_delim) {
                boundaries.push_back(i);
            }
            if (inst_o >= 0 && id == inst_o) {
                last_u_start = i + 1;
                last_u_end = 0;
            } else if (inst_c >= 0 && id == inst_c && last_u_start > 0 && last_u_end == 0) {
                last_u_end = i;
            }
        }
        seed_prompt_echo(prompt_ids.data(), prompt_ids.size(),
                         boundaries, last_u_start, last_u_end, last_user_text);
    }

    bool prompt_echo_warn() const noexcept { return prompt_echo_warn_; }
    bool prompt_echo_hard_stop() const noexcept { return prompt_echo_hard_stop_; }
    bool ws_norm_hard_stop() const noexcept { return ws_norm_enabled && ws_norm_hard_stop_; }
    int ws_norm_period() const noexcept { return ws_norm_period_; }
    int ws_norm_count() const noexcept { return ws_norm_count_; }
    bool mutated_suffix_hard_stop() const noexcept { return mutated_suffix_enabled && ms_hard_stop_; }
    int mutated_suffix_kind() const noexcept { return ms_kind_; }
    int mutated_suffix_period() const noexcept { return ms_period_; }
    int mutated_suffix_repeats() const noexcept { return ms_repeats_; }
    int mutated_suffix_diversity_permille() const noexcept { return ms_div_permille_; }

    bool due_for_check() const noexcept {
        const int every = fast_short_loop_enabled ? kFastCheckEvery : kCheckEvery;
        return tokens_seen > last_checked_tokens && (tokens_seen % every) == 0;
    }

    void mark_checked() noexcept {
        last_checked_tokens = tokens_seen;
    }

    void push(int64_t tok) noexcept {
        ring[static_cast<size_t>(head)] = tok;
        alpha_ring[static_cast<size_t>(head)] = 0;
        digit_ring_[static_cast<size_t>(head)] = 0;
        fence_or_table_ring_[static_cast<size_t>(head)] = 0;
        head = (head + 1) % kWindowCap;
        if (count < kWindowCap) ++count;
        ++tokens_seen;
        observe_prompt_echo_token(tok);
    }

    bool warmed_up() const noexcept { return tokens_seen >= kMinTokensWarmup; }

    // One-way latch: suspend the guard for the rest of the generation (only when allowed).
    void note_tool_call_started() noexcept {
        if (allow_tool_call_latch) tool_call_active = true;
    }

    // Scan one decoded content piece for tool-call start markers. Boundary-safe:
    // the last kMaxMarkerLen-1 chars of earlier content are prepended, so a marker
    // split across two pieces is still seen. No-op on no-tool turns (!allow_tool_call_latch).
    void observe_piece(const std::string& piece) noexcept {
        if (!allow_tool_call_latch || tool_call_active || piece.empty()) return;
        static constexpr const char* kMarkers[] = {
            "[TOOL_CALLS]", "[ARGS]", "<invoke", "</invoke>",
            "<tool_call", "</tool_call>", "<function=", "</parameter>",
        };
        std::string probe;
        probe.reserve(marker_probe.size() + piece.size());
        probe += marker_probe;
        probe += piece;
        for (const char* m : kMarkers) {
            if (probe.find(m) != std::string::npos) {
                note_tool_call_started();
                marker_probe.clear();
                return;
            }
        }
        if (probe.size() >= kMaxMarkerLen) {
            marker_probe = probe.substr(probe.size() - (kMaxMarkerLen - 1));
        } else {
            marker_probe = probe;
        }
    }

    // Feeds one decoded content token: pushes RAW token id (Prong 1), records letter
    // density, appends to bounded 8 KiB cue/notice tail, feeds Prong 2 skeleton ring
    // & Prong 3 prompt-echo tracker, and scans for tool-call start markers (when allowed).
    void observe(int64_t tok, const std::string& piece) noexcept {
        const bool was_in_fence_or_table =
            in_code_fence_ || line_is_md_table_row(cur_line_prefix_);
        if (!piece.empty()) {
            // Update line/fence/skeleton state BEFORE push() so echo fence flag is current.
            observe_heading_skeleton(tok, piece);
        } else {
            flush_open_num_run();
            push_skel_entry(tok, 0u);
        }
        push(tok);
        const size_t slot =
            static_cast<size_t>((head + kWindowCap - 1) % kWindowCap);
        if (was_in_fence_or_table || in_code_fence_ || line_is_md_table_row(cur_line_prefix_)) {
            fence_or_table_ring_[slot] = 1;
        }
        if (!piece.empty()) {
            if (piece_contains_letter(piece)) {
                alpha_ring[slot] = 1;
            }
            if (piece_contains_digit(piece)) {
                digit_ring_[slot] = 1;
            }
            cue_notice_tail += piece;
            if (cue_notice_tail.size() > kCueNoticeTailCap) {
                cue_notice_tail.erase(0, cue_notice_tail.size() - kCueNoticeTailCap);
            }
            if (ws_norm_enabled) {
                observe_ws_norm(piece);
            }
            if (mutated_suffix_enabled) {
                observe_mutated_suffix(tok, piece);
            }
        }
        observe_piece(piece);
    }

    // Linearize the ring chronologically into out[0..count-1]; returns count.
    int linearize(int64_t* out) const noexcept {
        const int start = (count < kWindowCap) ? 0 : head;
        for (int i = 0; i < count; ++i) {
            out[i] = ring[static_cast<size_t>((start + i) % kWindowCap)];
        }
        return count;
    }

    // Deterministic UNION window coverage metric in permille [0, 1000] over RAW token ids
    // (window up to 2048 -> catches exact repeats up to period 512). Uses member 4096-slot
    // hash table (zero per-check heap allocation).
    int window_coverage_permille() const noexcept {
        const int W = count;
        if (W < kNGramLen) return 0;
        int64_t linear[kWindowCap];
        linearize(linear);
        const int positions = W - kNGramLen + 1;
        if (cov_keys_.size() < static_cast<size_t>(kHashTableSlots)) {
            cov_keys_.assign(static_cast<size_t>(kHashTableSlots), 0ULL);
            cov_counts_.assign(static_cast<size_t>(kHashTableSlots), 0u);
        } else {
            std::fill(cov_counts_.begin(), cov_counts_.end(), static_cast<uint16_t>(0u));
        }
        constexpr size_t kMask = static_cast<size_t>(kHashTableSlots - 1);
        for (int i = 0; i < positions; ++i) {
            const uint64_t h = ThinkLoopDetector::hash_ngram(linear + i, kNGramLen);
            size_t slot = static_cast<size_t>(h) & kMask;
            while (cov_counts_[slot] != 0 && cov_keys_[slot] != h) {
                slot = (slot + 1) & kMask;
            }
            if (cov_counts_[slot] == 0) {
                cov_keys_[slot] = h;
                cov_counts_[slot] = 1;
            } else if (cov_counts_[slot] < 65535u) {
                ++cov_counts_[slot];
            }
        }
        uint8_t covered[kWindowCap] = {};
        for (int i = 0; i < positions; ++i) {
            const uint64_t h = ThinkLoopDetector::hash_ngram(linear + i, kNGramLen);
            size_t slot = static_cast<size_t>(h) & kMask;
            while (cov_counts_[slot] != 0 && cov_keys_[slot] != h) {
                slot = (slot + 1) & kMask;
            }
            if (cov_counts_[slot] >= static_cast<uint16_t>(kMinRepeats)) {
                for (int j = 0; j < kNGramLen; ++j) {
                    covered[i + j] = 1;
                }
            }
        }
        int covered_tokens = 0;
        for (int i = 0; i < W; ++i) {
            covered_tokens += covered[i] != 0 ? 1 : 0;
        }
        return static_cast<int>(
            (static_cast<int64_t>(covered_tokens) * 1000) / W);
    }

    // B-3.1c + B3: natural-language lexical density of the window in permille [0, 1000].
    int window_lexical_permille() const noexcept {
        const int W = count;
        if (W <= 0) return 0;
        const int start = (count < kWindowCap) ? 0 : head;
        int alpha = 0;
        for (int i = 0; i < count; ++i) {
            alpha += alpha_ring[static_cast<size_t>((start + i) % kWindowCap)] != 0
                         ? 1
                         : 0;
        }
        return static_cast<int>((static_cast<int64_t>(alpha) * 1000) / W);
    }

    // Prong 2: Targeted Markdown heading-ordinal periodic loop detector over the
    // separate 4096-entry digit-stripped skeleton ring.
    bool check_heading_ordinal_loop() const noexcept {
        const int N = skel_count_;
        if (N < kHeadingMinPeriod * kHeadingMinCycles) return false;
        if (num_run_count_ < kHeadingMinCycles) return false;

        // Linearize skeleton ring into member buffer (zero per-check heap alloc).
        if (skel_ring_.size() < static_cast<size_t>(kHeadingRingCap)) return false;
        if (num_runs_.size() < static_cast<size_t>(kHeadingNumRunCap)) return false;
        if (skel_lin_.size() < static_cast<size_t>(kHeadingRingCap)) {
            skel_lin_.resize(static_cast<size_t>(kHeadingRingCap));
        }
        if (nr_lin_.size() < static_cast<size_t>(kHeadingNumRunCap)) {
            nr_lin_.resize(static_cast<size_t>(kHeadingNumRunCap));
        }
        const int s_start = (skel_count_ < kHeadingRingCap) ? 0 : skel_head_;
        for (int i = 0; i < N; ++i) {
            skel_lin_[static_cast<size_t>(i)] =
                skel_ring_[static_cast<size_t>((s_start + i) % kHeadingRingCap)];
        }
        // Linearize numeric-run ring into member buffer.
        const int NR = num_run_count_;
        const int nr_start = (num_run_count_ < kHeadingNumRunCap) ? 0 : num_run_head_;
        for (int i = 0; i < NR; ++i) {
            nr_lin_[static_cast<size_t>(i)] =
                num_runs_[static_cast<size_t>((nr_start + i) % kHeadingNumRunCap)];
        }

        const uint64_t base_pos = skel_total_ - static_cast<uint64_t>(N);
        const int max_p = std::min(kHeadingMaxPeriod, N / kHeadingMinCycles);

        for (int P = kHeadingMinPeriod; P <= max_p; ++P) {
            const int start = N - kHeadingMinCycles * P;
            // Fast 4-probe rejection across cycles before full equality scan.
            const int last = N - 1;
            if (skel_lin_[static_cast<size_t>(last)].id != skel_lin_[static_cast<size_t>(last - P)].id ||
                skel_lin_[static_cast<size_t>(last - P)].id != skel_lin_[static_cast<size_t>(last - 2 * P)].id ||
                skel_lin_[static_cast<size_t>(last - P / 2)].id != skel_lin_[static_cast<size_t>(last - P / 2 - P)].id ||
                skel_lin_[static_cast<size_t>(start)].id != skel_lin_[static_cast<size_t>(start + P)].id) {
                continue;
            }

            // (1) Skeleton equal at lag P over >= 6 full cycles.
            bool skel_eq = true;
            const int cmp_len = (kHeadingMinCycles - 1) * P;
            for (int i = 0; i < cmp_len; ++i) {
                if (skel_lin_[static_cast<size_t>(start + i)].id !=
                    skel_lin_[static_cast<size_t>(start + i + P)].id) {
                    skel_eq = false;
                    break;
                }
            }
            if (!skel_eq) continue;

            // (2) Lexical density >= 300‰ over the 6 cycles (and not inside code fence / table).
            int alpha_cnt = 0;
            int fence_cnt = 0;
            for (int i = start; i < N; ++i) {
                const uint8_t f = skel_lin_[static_cast<size_t>(i)].flags;
                if (f & kSkelFlagLetter) ++alpha_cnt;
                if (f & kSkelFlagFence) ++fence_cnt;
            }
            const int total_win = kHeadingMinCycles * P;
            if ((static_cast<int64_t>(alpha_cnt) * 1000) / total_win < kMinLexicalPermille) {
                continue;
            }
            if (fence_cnt * 2 >= total_win) continue;

            // (3) Partition numeric runs across the 6 full cycles.
            const uint64_t win_lo = base_pos + static_cast<uint64_t>(start);
            // Binary search for first numeric run >= win_lo.
            int lo = 0, hi = NR;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (nr_lin_[static_cast<size_t>(mid)].skel_pos < win_lo) lo = mid + 1;
                else hi = mid;
            }

            int cyc_beg[kHeadingMinCycles];
            int cyc_cnt[kHeadingMinCycles];
            int cursor = lo;
            bool counts_ok = true;
            for (int c = 0; c < kHeadingMinCycles; ++c) {
                const uint64_t c_lo = win_lo + static_cast<uint64_t>(c) * static_cast<uint64_t>(P);
                const uint64_t c_hi = c_lo + static_cast<uint64_t>(P);
                while (cursor < NR && nr_lin_[static_cast<size_t>(cursor)].skel_pos < c_lo) ++cursor;
                cyc_beg[c] = cursor;
                int cnt = 0;
                while (cursor < NR && nr_lin_[static_cast<size_t>(cursor)].skel_pos < c_hi) {
                    ++cursor;
                    ++cnt;
                }
                cyc_cnt[c] = cnt;
                if (c == 0) {
                    if (cnt < 1) { counts_ok = false; break; }
                } else if (cnt != cyc_cnt[0]) {
                    counts_ok = false;
                    break;
                }
            }
            if (!counts_ok) continue;

            const int K = cyc_cnt[0];
            // (4) Verify exact relative offsets and identify the SINGLE varying slot.
            bool offsets_ok = true;
            int varying_slots = 0;
            int varying_j = -1;
            for (int j = 0; j < K; ++j) {
                const uint64_t rel0 =
                    nr_lin_[static_cast<size_t>(cyc_beg[0] + j)].skel_pos - win_lo;
                const uint64_t val0 = nr_lin_[static_cast<size_t>(cyc_beg[0] + j)].val;
                bool any_diff = false;
                for (int c = 1; c < kHeadingMinCycles; ++c) {
                    const uint64_t c_lo =
                        win_lo + static_cast<uint64_t>(c) * static_cast<uint64_t>(P);
                    const auto& e = nr_lin_[static_cast<size_t>(cyc_beg[c] + j)];
                    if (e.skel_pos - c_lo != rel0) {
                        offsets_ok = false;
                        break;
                    }
                    if (e.val != val0) any_diff = true;
                }
                if (!offsets_ok) break;
                if (any_diff) {
                    ++varying_slots;
                    varying_j = j;
                    if (varying_slots > 1) break;
                }
            }
            if (!offsets_ok || varying_slots != 1 || varying_j < 0) continue;

            // (5) That ONE varying run must sit on a ^#{1,6}\s line (not in fence / table)
            //     and rise by EXACTLY +1 per cycle across all 6 cycles.
            bool heading_inc_ok = true;
            for (int c = 0; c < kHeadingMinCycles; ++c) {
                const auto& e = nr_lin_[static_cast<size_t>(cyc_beg[c] + varying_j)];
                if (!e.on_heading || e.in_fence || e.in_table) {
                    heading_inc_ok = false;
                    break;
                }
                if (c > 0) {
                    const auto& prev = nr_lin_[static_cast<size_t>(cyc_beg[c - 1] + varying_j)];
                    if (e.val != prev.val + 1ULL) {
                        heading_inc_ok = false;
                        break;
                    }
                }
            }
            if (!heading_inc_ok) continue;

            // (6) >= 48 contiguous identical non-digit tokens per cycle.
            int max_gap = 0;
            uint64_t prev_rel = 0;
            uint64_t first_rel = 0;
            for (int j = 0; j < K; ++j) {
                const uint64_t rel =
                    nr_lin_[static_cast<size_t>(cyc_beg[0] + j)].skel_pos - win_lo;
                if (j == 0) {
                    first_rel = rel;
                    if (static_cast<int>(rel) > max_gap) max_gap = static_cast<int>(rel);
                } else {
                    const int gap = static_cast<int>(rel - prev_rel);
                    if (gap > max_gap) max_gap = gap;
                }
                prev_rel = rel;
            }
            const int tail_gap = P - static_cast<int>(prev_rel);
            const int wrap_gap = std::min(P, tail_gap + static_cast<int>(first_rel));
            if (wrap_gap > max_gap) max_gap = wrap_gap;
            if (max_gap < kHeadingMinNonDigitRun) continue;

            return true;
        }
        return false;
    }

    // Prong 2b: Targeted short inline-ordinal periodic loop detector over the
    // existing 4096-entry digit-stripped skeleton ring (catches loops such as
    // "190 Cu (copper), 191 Cu (copper), ...").
    bool check_inline_ordinal_loop() const noexcept {
        const int N = skel_count_;
        if (N < kInlineOrdinalMinPeriod * kInlineOrdinalMinCycles) return false;
        if (num_run_count_ < kInlineOrdinalMinCycles) return false;

        if (skel_ring_.size() < static_cast<size_t>(kHeadingRingCap)) return false;
        if (num_runs_.size() < static_cast<size_t>(kHeadingNumRunCap)) return false;
        if (skel_lin_.size() < static_cast<size_t>(kHeadingRingCap)) {
            skel_lin_.resize(static_cast<size_t>(kHeadingRingCap));
        }
        if (nr_lin_.size() < static_cast<size_t>(kHeadingNumRunCap)) {
            nr_lin_.resize(static_cast<size_t>(kHeadingNumRunCap));
        }
        const int s_start = (skel_count_ < kHeadingRingCap) ? 0 : skel_head_;
        for (int i = 0; i < N; ++i) {
            skel_lin_[static_cast<size_t>(i)] =
                skel_ring_[static_cast<size_t>((s_start + i) % kHeadingRingCap)];
        }
        const int NR = num_run_count_;
        const int nr_start = (num_run_count_ < kHeadingNumRunCap) ? 0 : num_run_head_;
        for (int i = 0; i < NR; ++i) {
            nr_lin_[static_cast<size_t>(i)] =
                num_runs_[static_cast<size_t>((nr_start + i) % kHeadingNumRunCap)];
        }

        const uint64_t base_pos = skel_total_ - static_cast<uint64_t>(N);
        const int max_p = std::min(kInlineOrdinalMaxPeriod, N / kInlineOrdinalMinCycles);

        for (int P = kInlineOrdinalMinPeriod; P <= max_p; ++P) {
            const int total_win = kInlineOrdinalMinCycles * P;
            const int start = N - total_win;
            const int last = N - 1;
            if (skel_lin_[static_cast<size_t>(last)].id != skel_lin_[static_cast<size_t>(last - P)].id ||
                skel_lin_[static_cast<size_t>(last - P)].id != skel_lin_[static_cast<size_t>(last - 2 * P)].id ||
                skel_lin_[static_cast<size_t>(last - P / 2)].id != skel_lin_[static_cast<size_t>(last - P / 2 - P)].id ||
                skel_lin_[static_cast<size_t>(start)].id != skel_lin_[static_cast<size_t>(start + P)].id) {
                continue;
            }

            // (a) Exact skeleton identity across all 8 cycles.
            bool skel_eq = true;
            const int cmp_len = (kInlineOrdinalMinCycles - 1) * P;
            for (int i = 0; i < cmp_len; ++i) {
                if (skel_lin_[static_cast<size_t>(start + i)].id !=
                    skel_lin_[static_cast<size_t>(start + i + P)].id) {
                    skel_eq = false;
                    break;
                }
            }
            if (!skel_eq) continue;

            // (b) Lexical density >= 300‰ and (c) majority of window not inside code fence.
            int alpha_cnt = 0;
            int fence_cnt = 0;
            for (int i = start; i < N; ++i) {
                const uint8_t f = skel_lin_[static_cast<size_t>(i)].flags;
                if (f & kSkelFlagLetter) ++alpha_cnt;
                if (f & kSkelFlagFence) ++fence_cnt;
            }
            if ((static_cast<int64_t>(alpha_cnt) * 1000) / total_win < kMinLexicalPermille) {
                continue;
            }
            if (fence_cnt * 2 >= total_win) continue;

            // (d) Partition numeric runs across all 8 consecutive cycles.
            const uint64_t win_lo = base_pos + static_cast<uint64_t>(start);
            int lo = 0, hi = NR;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (nr_lin_[static_cast<size_t>(mid)].skel_pos < win_lo) lo = mid + 1;
                else hi = mid;
            }

            int cyc_beg[kInlineOrdinalMinCycles];
            int cyc_cnt[kInlineOrdinalMinCycles];
            int cursor = lo;
            bool counts_ok = true;
            for (int c = 0; c < kInlineOrdinalMinCycles; ++c) {
                const uint64_t c_lo = win_lo + static_cast<uint64_t>(c) * static_cast<uint64_t>(P);
                const uint64_t c_hi = c_lo + static_cast<uint64_t>(P);
                while (cursor < NR && nr_lin_[static_cast<size_t>(cursor)].skel_pos < c_lo) ++cursor;
                cyc_beg[c] = cursor;
                int cnt = 0;
                while (cursor < NR && nr_lin_[static_cast<size_t>(cursor)].skel_pos < c_hi) {
                    ++cursor;
                    ++cnt;
                }
                cyc_cnt[c] = cnt;
                if (c == 0) {
                    if (cnt < 1) { counts_ok = false; break; }
                } else if (cnt != cyc_cnt[0]) {
                    counts_ok = false;
                    break;
                }
            }
            if (!counts_ok) continue;

            const int K = cyc_cnt[0];
            bool offsets_ok = true;
            int varying_slots = 0;
            int varying_js[4] = {-1, -1, -1, -1};
            for (int j = 0; j < K; ++j) {
                const uint64_t rel0 =
                    nr_lin_[static_cast<size_t>(cyc_beg[0] + j)].skel_pos - win_lo;
                const uint64_t val0 = nr_lin_[static_cast<size_t>(cyc_beg[0] + j)].val;
                bool any_diff = false;
                for (int c = 1; c < kInlineOrdinalMinCycles; ++c) {
                    const uint64_t c_lo =
                        win_lo + static_cast<uint64_t>(c) * static_cast<uint64_t>(P);
                    const auto& e = nr_lin_[static_cast<size_t>(cyc_beg[c] + j)];
                    if (e.skel_pos - c_lo != rel0) {
                        offsets_ok = false;
                        break;
                    }
                    if (e.val != val0) any_diff = true;
                }
                if (!offsets_ok) break;
                if (any_diff) {
                    if (varying_slots < 4) varying_js[varying_slots] = j;
                    ++varying_slots;
                    if (varying_slots > 4) break;
                }
            }
            if (!offsets_ok || varying_slots < 1 || varying_slots > 4) continue;

            // (c) Every varying run not in fence or markdown table, and (e) strictly +1 across all 8 cycles.
            bool inc_ok = true;
            for (int v = 0; v < varying_slots && inc_ok; ++v) {
                const int vj = varying_js[v];
                for (int c = 0; c < kInlineOrdinalMinCycles; ++c) {
                    const auto& e = nr_lin_[static_cast<size_t>(cyc_beg[c] + vj)];
                    if (e.in_fence || e.in_table) {
                        inc_ok = false;
                        break;
                    }
                    if (c > 0) {
                        const auto& prev = nr_lin_[static_cast<size_t>(cyc_beg[c - 1] + vj)];
                        if (e.val != prev.val + 1ULL) {
                            inc_ok = false;
                            break;
                        }
                    }
                }
            }
            if (!inc_ok) continue;

            return true;
        }
        return false;
    }

    // Prong 1b: fast exact short/medium-period & pure digit-cycle tail loop detector
    // over raw token ring. Opt-in via fast_short_loop_enabled (active inside [THINK]
    // via think_loop_guard). Fires well before kMinTokensWarmup so tight phrase loops
    // and pure digit repeats cannot poison GDP-H3 state.
    bool check_fast_short_period_loop() const noexcept {
        if (in_code_fence_ || line_is_md_table_row(cur_line_prefix_)) return false;
        if (count < kFastShortLoopMinPeriod * 12) return false;

        const int start_base = (count < kWindowCap) ? 0 : head;
        auto ring_at = [&](int idx) noexcept -> int64_t {
            return ring[static_cast<size_t>((start_base + idx) % kWindowCap)];
        };
        auto alpha_at = [&](int idx) noexcept -> uint8_t {
            return alpha_ring[static_cast<size_t>((start_base + idx) % kWindowCap)];
        };
        auto digit_at = [&](int idx) noexcept -> uint8_t {
            return digit_ring_[static_cast<size_t>((start_base + idx) % kWindowCap)];
        };

        const int last = count - 1;

        // (a) Pure digit-cycle check (P in [1, 8], >= kFastDigitLoopMinWindow tokens of
        //     consecutive identical cycles, >= 800‰ digit tokens).
        for (int P = kFastShortLoopMinPeriod; P <= kFastDigitLoopMaxPeriod; ++P) {
            const int reps = (kFastDigitLoopMinWindow + P - 1) / P;
            const int total_win = reps * P;
            if (count < total_win) continue;

            if (ring_at(last) != ring_at(last - P) ||
                ring_at(last - P) != ring_at(last - 2 * P)) {
                continue;
            }

            const int tail_start = count - total_win;
            const int cmp_len = (reps - 1) * P;
            bool eq = true;
            for (int i = 0; i < cmp_len; ++i) {
                if (ring_at(tail_start + i) != ring_at(tail_start + i + P)) {
                    eq = false;
                    break;
                }
            }
            if (!eq) continue;

            int digit_cnt = 0;
            for (int i = tail_start; i < count; ++i) {
                digit_cnt += digit_at(i) != 0 ? 1 : 0;
            }
            if ((static_cast<int64_t>(digit_cnt) * 1000) / total_win >= kFastDigitPermille) {
                return true;
            }
        }

        // (b) Exact lexical period check (P in [1, 48] with 12/8/6 repeats; P in [49, 128] with 4 repeats).
        for (int P = kFastShortLoopMinPeriod; P <= kFastShortLoopMaxPeriod; ++P) {
            const int repeats = (P <= 2) ? 12 : ((P <= 6) ? 8 : ((P <= 48) ? 6 : 4));
            const int total_win = repeats * P;
            if (count < total_win) continue;

            // Fast 2-lag probe on the newest token before full cycle scan.
            if (ring_at(last) != ring_at(last - P) ||
                ring_at(last - P) != ring_at(last - 2 * P)) {
                continue;
            }

            const int tail_start = count - total_win;
            const int cmp_len = (repeats - 1) * P;
            bool eq = true;
            for (int i = 0; i < cmp_len; ++i) {
                if (ring_at(tail_start + i) != ring_at(tail_start + i + P)) {
                    eq = false;
                    break;
                }
            }
            if (!eq) continue;

            int alpha_cnt = 0;
            for (int i = tail_start; i < count; ++i) {
                alpha_cnt += alpha_at(i) != 0 ? 1 : 0;
            }
            if ((static_cast<int64_t>(alpha_cnt) * 1000) / total_win < kMinLexicalPermille) {
                continue;
            }
            return true;
        }
        return false;
    }

    // Prong 1c: sliding 16-gram frequency guard catching paraphrased [THINK] loops
    // where exact periodicity is broken by tiny per-paragraph word swaps (seq=208).
    // Opt-in via fast_short_loop_enabled; zero per-check heap allocation.
    bool check_fast_ngram_loop() const noexcept {
        if (in_code_fence_ || line_is_md_table_row(cur_line_prefix_)) return false;
        const int W = std::min(count, kFastNGramWindow);
        if (W < kFastNGramMinWindow) return false;

        const int start_base = (count < kWindowCap) ? 0 : head;
        const int win_start = count - W;
        int64_t linear[kFastNGramWindow];
        uint8_t alpha_lin[kFastNGramWindow];
        uint8_t digit_lin[kFastNGramWindow];
        uint8_t fence_lin[kFastNGramWindow];
        for (int i = 0; i < W; ++i) {
            const size_t slot = static_cast<size_t>((start_base + win_start + i) % kWindowCap);
            linear[i] = ring[slot];
            alpha_lin[i] = alpha_ring[slot];
            digit_lin[i] = digit_ring_[slot];
            fence_lin[i] = fence_or_table_ring_[slot];
        }

        if (fast_ng_keys_.size() < static_cast<size_t>(kFastNGramTableSlots)) {
            fast_ng_keys_.assign(static_cast<size_t>(kFastNGramTableSlots), 0ULL);
            fast_ng_counts_.assign(static_cast<size_t>(kFastNGramTableSlots), 0u);
            fast_ng_last_pos_.assign(static_cast<size_t>(kFastNGramTableSlots), 0u);
            fast_ng_gap_fp_.assign(static_cast<size_t>(kFastNGramTableSlots), 0ULL);
            fast_ng_flags_.assign(static_cast<size_t>(kFastNGramTableSlots), 0u);
        } else {
            std::fill(fast_ng_counts_.begin(), fast_ng_counts_.end(), static_cast<uint16_t>(0u));
        }

        int alpha_in_win = 0;
        int fence_in_win = 0;
        for (int j = 0; j < kFastNGramLen; ++j) {
            alpha_in_win += alpha_lin[j] != 0 ? 1 : 0;
            fence_in_win += fence_lin[j] != 0 ? 1 : 0;
        }

        constexpr size_t kMask = static_cast<size_t>(kFastNGramTableSlots - 1);
        const int positions = W - kFastNGramLen + 1;
        for (int pos = 0; pos < positions; ++pos) {
            if (fence_in_win == 0 && alpha_in_win >= kFastNGramMinAlpha) {
                const uint64_t h = ThinkLoopDetector::hash_ngram(linear + pos, kFastNGramLen);
                size_t slot = static_cast<size_t>(h) & kMask;
                while (fast_ng_counts_[slot] != 0 && fast_ng_keys_[slot] != h) {
                    slot = (slot + 1) & kMask;
                }
                if (fast_ng_counts_[slot] == 0) {
                    fast_ng_keys_[slot] = h;
                    fast_ng_counts_[slot] = 1;
                    fast_ng_last_pos_[slot] = static_cast<uint16_t>(pos);
                    fast_ng_gap_fp_[slot] = 0ULL;
                    fast_ng_flags_[slot] = 0u;
                } else if (pos - static_cast<int>(fast_ng_last_pos_[slot]) >= kFastNGramLen) {
                    const int gap_start = static_cast<int>(fast_ng_last_pos_[slot]) + kFastNGramLen;
                    uint64_t gap_fp = 14695981039346656037ULL;
                    bool saw_digit = false;
                    for (int j = gap_start; j < pos; ++j) {
                        if (digit_lin[j] != 0) {
                            saw_digit = true;
                            gap_fp ^= static_cast<uint64_t>(linear[j]);
                            gap_fp *= 1099511628211ULL;
                        }
                    }
                    uint8_t flags = fast_ng_flags_[slot];
                    if (saw_digit) {
                        if ((flags & kFastNgFlagHasGapFp) == 0u) {
                            flags |= kFastNgFlagHasGapFp;
                            fast_ng_gap_fp_[slot] = gap_fp;
                        } else if (gap_fp != fast_ng_gap_fp_[slot]) {
                            flags |= kFastNgFlagDigitVaried;
                        }
                        fast_ng_flags_[slot] = flags;
                    }
                    ++fast_ng_counts_[slot];
                    fast_ng_last_pos_[slot] = static_cast<uint16_t>(pos);
                    const uint16_t min_reps =
                        (flags & kFastNgFlagDigitVaried) != 0u
                            ? static_cast<uint16_t>(kFastNGramDigitVariedMinRepeats)
                            : static_cast<uint16_t>(kFastNGramMinRepeats);
                    if (fast_ng_counts_[slot] >= min_reps) {
                        return true;
                    }
                }
            }
            if (pos + kFastNGramLen < W) {
                alpha_in_win += (alpha_lin[pos + kFastNGramLen] != 0 ? 1 : 0) -
                                (alpha_lin[pos] != 0 ? 1 : 0);
                fence_in_win += (fence_lin[pos + kFastNGramLen] != 0 ? 1 : 0) -
                                (fence_lin[pos] != 0 ? 1 : 0);
            }
        }
        return false;
    }

    // Prong 4 (W106 T12): zero-alloc whitespace-normalized repeating-cycle detector.
    // Detects any normalized pattern of length L in [24, 512] repeating >= 8 consecutive
    // times (including growing-indent Lean/code loops) while requiring >= 2 distinct
    // alphanumeric words per period so punctuation dividers never trigger.
    bool check_ws_norm_loop() const noexcept {
        if (!ws_norm_enabled) return false;
        if (ws_norm_hard_stop_) return true;
        const int N = ws_norm_count_;
        if (N < kWsNormMinPeriod * kWsNormMinCycles) return false;
        const int last = N - 1;
        const int max_p = std::min(kWsNormMaxPeriod, N / kWsNormMinCycles);
        for (int P = kWsNormMinPeriod; P <= max_p; ++P) {
            // Longer tool payloads often contain repeated JSON records. Keep short
            // source-code runaway detection prompt while requiring a longer streak.
            const int cycles = tool_call_active && P >= 64
                ? std::min(16, kWsNormRingCap / P) : kWsNormMinCycles;
            if (N < cycles * P) continue;
            const char c0 = ws_norm_at(last);
            if (c0 != ws_norm_at(last - P) ||
                c0 != ws_norm_at(last - 2 * P) ||
                c0 != ws_norm_at(last - 3 * P) ||
                ws_norm_at(last - P / 2) != ws_norm_at(last - P / 2 - P) ||
                ws_norm_at(last - P + 1) != ws_norm_at(last - 2 * P + 1)) {
                continue;
            }
            const int start = N - cycles * P;
            const int cmp_len = (cycles - 1) * P;
            bool eq = true;
            for (int i = 0; i < cmp_len; ++i) {
                if (ws_norm_at(start + i) != ws_norm_at(start + i + P)) {
                    eq = false;
                    break;
                }
            }
            if (!eq) continue;
            if (!ws_norm_has_two_distinct_words(N - P, P)) continue;
            ws_norm_hard_stop_ = true;
            ws_norm_period_ = P;
            return true;
        }
        return false;
    }

    // Check point (callers gate the every-kCheckEvery cadence). Returns true
    // when any prong demands a stop and records `last_trigger`.
    bool check(const std::string& recent_content_text) noexcept {
        // Prong 4 (W106 T12): runs for BOTH answer and tool-call phases and before
        // the 1024-token warmup gate so growing-indent loops abort at cycle 8.
        if (ws_norm_enabled && (ws_norm_hard_stop_ || check_ws_norm_loop())) {
            last_trigger = ContentLoopTrigger::WsNormalized;
            return true;
        }
        // Prong 5 (W109): latched in observe(); like Prong 4 it also fires inside tool calls.
        if (mutated_suffix_hard_stop()) {
            last_trigger = ContentLoopTrigger::MutatedSuffix;
            return true;
        }
        if (tool_call_active) return false; // never cut inside an active tool call
        // Prong 3: strict prompt-echo hard stop (conditions a/b/c only; 256-tok warn alone never stops)
        if (prompt_echo_hard_stop_) {
            last_trigger = ContentLoopTrigger::PromptEcho;
            return true;
        }
        // Prong 2: targeted Markdown heading-ordinal periodic loop (#### 14..133)
        if (check_heading_ordinal_loop()) {
            last_trigger = ContentLoopTrigger::HeadingOrdinal;
            return true;
        }
        // Prong 2b: short inline-ordinal periodic loop (190 Cu (copper), 191 Cu (copper), ...)
        // Opt-in via inline_ordinal_enabled (active inside [THINK] via think_loop_guard with
        // graceful force_close_early recovery; off by default in content phase to preserve
        // legitimate numbered SQL/JSON/counter-loop outputs guarded by Audit2b P1 & PR3).
        if (inline_ordinal_enabled && check_inline_ordinal_loop()) {
            last_trigger = ContentLoopTrigger::InlineOrdinal;
            return true;
        }
        // Prong 1b: fast exact short/medium-period & digit-cycle tail loop detector (opt-in for [THINK]).
        if (fast_short_loop_enabled && check_fast_short_period_loop()) {
            last_trigger = ContentLoopTrigger::Exact;
            return true;
        }
        // Prong 1c: fast sliding 16-gram frequency guard for paraphrased [THINK] loops (opt-in).
        if (fast_short_loop_enabled && check_fast_ngram_loop()) {
            last_trigger = ContentLoopTrigger::Exact;
            return true;
        }
        if (!warmed_up()) return false;
        const int tail_repeats =
            count_cue_notice_fragment_repeats(cue_notice_tail);
        const int passed_repeats =
            count_cue_notice_fragment_repeats(recent_content_text);
        if (std::max(tail_repeats, passed_repeats) >= kMinRepeats) {
            last_trigger = ContentLoopTrigger::CueNoticeEcho;
            return true; // cue/notice echo: kMinRepeats repeats suffice at saturation
        }
        if (window_coverage_permille() >= kCoveragePermille &&
            window_lexical_permille() >= kMinLexicalPermille) {
            ++coverage_streak;
            if (coverage_streak >= kConsecutiveChecks) {
                last_trigger = ContentLoopTrigger::Exact;
                return true;
            }
            return false;
        }
        coverage_streak = 0;
        return false;
    }

private:
    // ---- Prong 5 (W109): mutated-suffix runaway breaker ----
    static uint8_t ms_piece_flags(const std::string& piece) noexcept {
        uint8_t f = 0;
        for (unsigned char c : piece) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) f |= kMsFlagLetter;
            else if (c == ',' || c == '\n' || c == '\r') f |= (kMsFlagSep | kMsFlagHardSep);
            else if (c == ';' || c == '|') f |= kMsFlagSep;
            else if (c == ' ' || c == '\t') f |= kMsFlagHardSep;
        }
        return f;
    }
    static char ms_piece_single_char(const std::string& piece) noexcept {
        if (piece.empty()) return 0;
        const char c0 = piece[0];
        for (char c : piece) if (c != c0) return 0;
        return c0;
    }
    int ms_idx(int back) const noexcept { // back = 0 -> newest token
        return (ms_head_ - 1 - back) & (kMsRingCap - 1);
    }
    // A motif is lexical when it carries an ASCII letter, no list/table/line separator
    // (JSON/CSV arrays, markdown tables and repeated lines are excluded) and is not one
    // repeated character ("AAAA" base64 padding, "xxxx" placeholders, "----" dividers).
    bool ms_motif_is_lexical(int p) const noexcept {
        bool letter = false;
        char single = ms_single_ch_[static_cast<size_t>(ms_idx(0))];
        for (int k = 0; k < p; ++k) {
            const size_t i = static_cast<size_t>(ms_idx(k));
            const uint8_t f = ms_flags_[i];
            if (f & kMsFlagSep) return false;
            if (f & kMsFlagLetter) letter = true;
            if (ms_single_ch_[i] != single) single = 0;
        }
        return letter && single == 0;
    }
    // W124-C2: compact inline delimiter motif (allows '|' / ';' with zero spaces/commas/newlines),
    // catching tool-call regex runaways like "|K4V2|K4V2|..." while preserving tables/JSON/CSV.
    bool ms_motif_is_compact_lexical(int p) const noexcept {
        bool letter = false;
        char single = ms_single_ch_[static_cast<size_t>(ms_idx(0))];
        for (int k = 0; k < p; ++k) {
            const size_t i = static_cast<size_t>(ms_idx(k));
            const uint8_t f = ms_flags_[i];
            if (f & kMsFlagHardSep) return false;
            if (f & kMsFlagLetter) letter = true;
            if (ms_single_ch_[i] != single) single = 0;
        }
        return letter && single == 0;
    }
    void observe_mutated_suffix(int64_t tok, const std::string& piece) noexcept {
        if (ms_hard_stop_) return;
        const size_t h = static_cast<size_t>(ms_head_);
        ms_tok_[h] = tok;
        ms_flags_[h] = ms_piece_flags(piece);
        ms_single_ch_[h] = ms_piece_single_char(piece);
        ms_head_ = (ms_head_ + 1) & (kMsRingCap - 1);
        if (ms_count_ < kMsRingCap) ++ms_count_;
        ++ms_seen_;
        // 5a: O(1) per token short-motif streak (run[p] = consecutive tok[i] == tok[i-p]).
        for (int p = 1; p <= kMsMaxPeriod; ++p) {
            if (ms_count_ > p && ms_tok_[static_cast<size_t>(ms_idx(0))] ==
                                     ms_tok_[static_cast<size_t>(ms_idx(p))]) {
                ++ms_run_[static_cast<size_t>(p)];
            } else {
                ms_run_[static_cast<size_t>(p)] = 0;
            }
            const int reps = (ms_run_[static_cast<size_t>(p)] + p) / p;
            const bool hit =
                (reps >= kMsMinRepeats && ms_motif_is_lexical(p)) ||
                (tool_call_active && reps >= kMsToolDelimMinRepeats && ms_motif_is_compact_lexical(p));
            if (hit) {
                ms_hard_stop_ = true;
                ms_kind_ = 1;
                ms_period_ = p;
                ms_repeats_ = reps;
                return;
            }
        }
        // 5b: bounded 4-gram diversity over the last <= 1024 tokens every 32 tokens.
        if (ms_seen_ >= kMsDivMinTokens && (ms_seen_ % kMsDivCheckEvery) == 0 &&
            check_mutated_suffix_diversity()) {
            ms_hard_stop_ = true;
            ms_kind_ = 2;
        }
    }
    bool check_mutated_suffix_diversity() const noexcept {
        const int W = ms_count_;
        if (W < 4) return false;
        int n = 0;
        for (int j = W - 1; j >= 3; --j) { // 4-gram ending at back index (W-1-j)
            const int b0 = W - 1 - j;
            bool letter = false, sep = false;
            uint64_t hh = 1469598103934665603ULL;
            for (int k = 0; k < 4; ++k) {
                const size_t i = static_cast<size_t>(ms_idx(b0 + k));
                const uint8_t f = ms_flags_[i];
                letter |= (f & kMsFlagLetter) != 0;
                sep |= (f & kMsFlagSep) != 0;
                hh ^= static_cast<uint64_t>(ms_tok_[i]) + 0x9E3779B97F4A7C15ULL + (hh << 6) + (hh >> 2);
                hh *= 1099511628211ULL;
            }
            // Count only lexical, separator-free 4-grams: whitespace/indent runs, ASCII
            // tables, JSON/CSV arrays and line-structured repeats never contribute.
            if (!letter || sep) continue;
            ms_hash_scratch_[static_cast<size_t>(n++)] = hh;
        }
        if (n < kMsDivMinCounted) {
            ms_div_permille_ = -1;
            return false;
        }
        std::sort(ms_hash_scratch_.begin(), ms_hash_scratch_.begin() + n);
        const int uniq = static_cast<int>(
            std::unique(ms_hash_scratch_.begin(), ms_hash_scratch_.begin() + n) - ms_hash_scratch_.begin());
        const int permille = static_cast<int>((static_cast<int64_t>(uniq) * 1000) / n);
        ms_div_permille_ = permille;
        return permille < kMsDivMaxUniquePermille;
    }

    char ws_norm_at(int idx) const noexcept {
        const int start = (ws_norm_count_ < kWsNormRingCap) ? 0 : ws_norm_head_;
        return ws_norm_ring_[static_cast<size_t>((start + idx) & (kWsNormRingCap - 1))];
    }

    void ws_norm_push_char(char ch) noexcept {
        ws_norm_ring_[static_cast<size_t>(ws_norm_head_)] = ch;
        ws_norm_head_ = (ws_norm_head_ + 1) & (kWsNormRingCap - 1);
        if (ws_norm_count_ < kWsNormRingCap) ++ws_norm_count_;
        ++ws_norm_since_check_;
    }

    static bool ws_norm_is_word_char(unsigned char c) noexcept {
        return std::isalnum(c) != 0 || c == '_';
    }

    bool ws_norm_has_two_distinct_words(int start, int len) const noexcept {
        if (len <= 0) return false;
        // Start scanning at a non-word delimiter so a cycle boundary mid-word
        // (e.g. "alpha alpha" shifted to "lpha ... a") never splits one word into two.
        int sep = -1;
        for (int k = 0; k < len; ++k) {
            if (!ws_norm_is_word_char(static_cast<unsigned char>(ws_norm_at(start + k)))) {
                sep = k;
                break;
            }
        }
        if (sep < 0) return false; // Entire period is one contiguous word token.

        bool has_first = false;
        uint64_t first_h = 0;
        int k = 0;
        while (k < len) {
            unsigned char c = static_cast<unsigned char>(ws_norm_at(start + ((sep + k) % len)));
            if (!ws_norm_is_word_char(c)) {
                ++k;
                continue;
            }
            uint64_t h = 14695981039346656037ULL;
            while (k < len) {
                c = static_cast<unsigned char>(ws_norm_at(start + ((sep + k) % len)));
                if (!ws_norm_is_word_char(c)) break;
                h ^= static_cast<uint64_t>(c);
                h *= 1099511628211ULL;
                ++k;
            }
            if (!has_first) {
                has_first = true;
                first_h = h;
            } else if (h != first_h) {
                return true;
            }
        }
        return false;
    }

    void observe_ws_norm(const std::string& piece) noexcept {
        if (ws_norm_hard_stop_) return;
        for (unsigned char uc : piece) {
            const char ch = static_cast<char>(uc);
            if (ch == '\r') continue;
            if (ch == '\n') {
                // Strip trailing spaces/tabs before '\n' and preserve line structure.
                ws_norm_pending_space_ = false;
                ws_norm_push_char('\n');
                ws_norm_at_bol_ = true;
                ws_norm_since_check_ = 0;
                if (check_ws_norm_loop()) return;
                continue;
            }
            if (ch == ' ' || ch == '\t') {
                // Strip leading indentation at BOL; collapse interior runs to one space.
                if (!ws_norm_at_bol_) {
                    ws_norm_pending_space_ = true;
                }
                continue;
            }
            if (ws_norm_pending_space_) {
                ws_norm_push_char(' ');
                ws_norm_pending_space_ = false;
            }
            ws_norm_push_char(ch);
            ws_norm_at_bol_ = false;
            if (ws_norm_since_check_ >= kWsNormCheckEvery) {
                ws_norm_since_check_ = 0;
                if (check_ws_norm_loop()) return;
            }
        }
    }

    static bool piece_contains_digit(const std::string& piece) noexcept {
        for (unsigned char c : piece) {
            if (c >= '0' && c <= '9') return true;
        }
        return false;
    }

    static bool line_is_atx_heading(const std::string& prefix) noexcept {
        size_t i = 0;
        while (i < prefix.size() && (prefix[i] == ' ' || prefix[i] == '\t')) ++i;
        int hashes = 0;
        while (i < prefix.size() && prefix[i] == '#' && hashes < 7) {
            ++hashes;
            ++i;
        }
        return hashes >= 1 && hashes <= 6 && i < prefix.size() &&
               (prefix[i] == ' ' || prefix[i] == '\t');
    }

    static bool line_is_md_table_row(const std::string& prefix) noexcept {
        size_t i = 0;
        while (i < prefix.size() && (prefix[i] == ' ' || prefix[i] == '\t')) ++i;
        return i < prefix.size() && prefix[i] == '|';
    }

    static bool line_starts_code_fence(const std::string& prefix) noexcept {
        size_t i = 0;
        while (i < prefix.size() && (prefix[i] == ' ' || prefix[i] == '\t')) ++i;
        if (i + 3 > prefix.size()) return false;
        return (prefix[i] == '`' && prefix[i + 1] == '`' && prefix[i + 2] == '`') ||
               (prefix[i] == '~' && prefix[i + 1] == '~' && prefix[i + 2] == '~');
    }

    static int64_t split_subpiece_id(std::string_view sub) noexcept {
        uint64_t h = 14695981039346656037ULL ^ 0x53504C4954534B45ULL; // domain tag "SPLITSKE"
        for (unsigned char c : sub) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        // Negative id space guarantees disjointness from non-negative vocab token IDs.
        return -static_cast<int64_t>((h & 0x7FFFFFFFFFFFFFFFULL) | 1ULL);
    }

    void advance_line_state_char(char ch) noexcept {
        if (ch == '\n') {
            cur_line_prefix_.clear();
            line_toggled_fence_ = false;
            return;
        }
        if (ch == '\r') return;
        if (cur_line_prefix_.size() < 24) {
            cur_line_prefix_.push_back(ch);
            if (!line_toggled_fence_ && line_starts_code_fence(cur_line_prefix_)) {
                in_code_fence_ = !in_code_fence_;
                line_toggled_fence_ = true;
            }
        }
    }

    void push_skel_entry(int64_t id, uint8_t flags) noexcept {
        if (skel_ring_.size() < static_cast<size_t>(kHeadingRingCap)) {
            skel_ring_.resize(static_cast<size_t>(kHeadingRingCap));
        }
        skel_ring_[static_cast<size_t>(skel_head_)] = SkelEntry{id, flags};
        skel_head_ = (skel_head_ + 1) % kHeadingRingCap;
        if (skel_count_ < kHeadingRingCap) ++skel_count_;
        ++skel_total_;
    }

    void flush_open_num_run() noexcept {
        if (!in_num_run_) return;
        if (num_runs_.size() < static_cast<size_t>(kHeadingNumRunCap)) {
            num_runs_.resize(static_cast<size_t>(kHeadingNumRunCap));
        }
        num_runs_[static_cast<size_t>(num_run_head_)] = NumRunEntry{
            cur_num_skel_pos_, cur_num_val_, cur_num_on_heading_,
            cur_num_in_fence_, cur_num_in_table_
        };
        num_run_head_ = (num_run_head_ + 1) % kHeadingNumRunCap;
        if (num_run_count_ < kHeadingNumRunCap) ++num_run_count_;
        in_num_run_ = false;
        cur_num_val_ = 0;
        cur_num_digits_ = 0;
    }

    void observe_heading_skeleton(int64_t tok, const std::string& piece) noexcept {
        bool has_digit = false;
        for (unsigned char c : piece) {
            if (c >= '0' && c <= '9') { has_digit = true; break; }
        }
        if (!has_digit) {
            flush_open_num_run();
            for (char c : piece) advance_line_state_char(c);
            uint8_t flags = 0;
            if (piece_contains_letter(piece)) flags |= kSkelFlagLetter;
            if (in_code_fence_) flags |= kSkelFlagFence;
            if (line_is_md_table_row(cur_line_prefix_)) flags |= kSkelFlagTable;
            push_skel_entry(tok, flags);
            return;
        }
        // Digit-containing piece: strip digit runs into NumRunEntry and push any
        // surrounding non-digit segments into the skeleton ring.
        size_t i = 0;
        while (i < piece.size()) {
            const unsigned char c = static_cast<unsigned char>(piece[i]);
            if (c >= '0' && c <= '9') {
                if (!in_num_run_) {
                    in_num_run_ = true;
                    cur_num_skel_pos_ = skel_total_;
                    cur_num_val_ = 0;
                    cur_num_digits_ = 0;
                    cur_num_on_heading_ = line_is_atx_heading(cur_line_prefix_);
                    cur_num_in_fence_ = in_code_fence_;
                    cur_num_in_table_ = line_is_md_table_row(cur_line_prefix_);
                }
                while (i < piece.size() && piece[i] >= '0' && piece[i] <= '9') {
                    if (cur_num_digits_ < 12) {
                        cur_num_val_ = cur_num_val_ * 10ULL + static_cast<uint64_t>(piece[i] - '0');
                    }
                    ++cur_num_digits_;
                    advance_line_state_char(piece[i]);
                    ++i;
                }
            } else {
                flush_open_num_run();
                const size_t seg_start = i;
                while (i < piece.size() && !(piece[i] >= '0' && piece[i] <= '9')) {
                    advance_line_state_char(piece[i]);
                    ++i;
                }
                const std::string sub = piece.substr(seg_start, i - seg_start);
                uint8_t flags = 0;
                if (piece_contains_letter(sub)) flags |= kSkelFlagLetter;
                if (in_code_fence_) flags |= kSkelFlagFence;
                if (line_is_md_table_row(cur_line_prefix_)) flags |= kSkelFlagTable;
                push_skel_entry(split_subpiece_id(sub), flags);
            }
        }
    }

    bool range_crosses_boundary(size_t lo_inclusive, size_t hi_exclusive) const noexcept {
        if (echo_boundaries_.empty() || hi_exclusive <= lo_inclusive + 1) return false;
        // A boundary token inside [lo_inclusive, hi_exclusive) with tokens on both sides,
        // or matching a delimiter token at idx in (lo_inclusive, hi_exclusive).
        auto it = std::lower_bound(echo_boundaries_.begin(), echo_boundaries_.end(), lo_inclusive + 1);
        return it != echo_boundaries_.end() && *it < hi_exclusive;
    }

    // W5 sign-off P1: (re-)record the span of a >=256-token cursor. The OUTPUT range is kept
    // next to the prompt range so a re-copy is only counted when the earlier copy sits at a
    // DISJOINT output position (identical blocks inside ONE faithful copy share one output range).
    void record_echo_span(const EchoCursor& c) noexcept {
        const int64_t out_end = c.start_content_tok + static_cast<int64_t>(c.matched_len);
        for (auto& sp : echo_spans_) {
            if (sp.cursor_id == c.cursor_id) {
                sp.prompt_start = c.start_prompt_idx;
                sp.prompt_end = c.next_prompt_idx;
                sp.out_start = c.start_content_tok;
                sp.out_end = out_end;
                return;
            }
        }
        if (echo_spans_.size() >= 64) {
            echo_spans_.erase(echo_spans_.begin());
        }
        echo_spans_.push_back(EchoSpan{c.start_prompt_idx, c.next_prompt_idx,
                                       c.start_content_tok, out_end, c.cursor_id});
    }

    // `live_ge256` = number of live cursors that matched >= 256 tokens at this output token
    // (including `c` itself). Callers record every span first (record_echo_span) so the check
    // below sees the current output end of all sibling cursors.
    void record_and_check_echo_cursor(const EchoCursor& c, int live_ge256) noexcept {
        if (c.matched_len < kPromptEchoWarnTokens) return;
        // P2-5: ordinary file-edit tool calls echo file content by design -> no loop_warn inside one.
        if (!tool_call_active) prompt_echo_warn_ = true;

        // Condition (a): copy crosses a message/role boundary
        if (c.crossed_boundary) {
            prompt_echo_hard_stop_ = true;
            return;
        }

        // Condition (b): the SAME prompt region copied a THIRD time at a DISJOINT output
        // position, outside a code fence (mirrors condition (c)). An earlier span counts
        // only if ALL THREE hold:
        //   (i)   it ended before this cursor's output began (earlier.out_end <= cur.out_start),
        //   (ii)  it contains the prompt position we are at right now,
        //   (iii) it overlaps this cursor's prompt range by >= 256 tokens.
        // Requiring `recopy >= max(live_ge256, 2)` lets legitimate 2-copy Search/Replace
        // (`old_string -> new_string`) and before/after diffs pass, keeps faithful single
        // rewrites of prompts containing `k` identical spans safe, and still cuts runaway
        // echo loops on the 3rd copy (or `(k+1)`-th copy when `k >= 3`).
        if (!c.ever_in_fence && !in_code_fence_) {
            const size_t cur_pos = (c.next_prompt_idx > 0) ? (c.next_prompt_idx - 1) : 0;
            int recopy = 0;
            for (const auto& sp : echo_spans_) {
                if (sp.cursor_id == c.cursor_id) continue;
                if (sp.out_end > c.start_content_tok) continue;                                 // (i)
                if (!(sp.prompt_start <= cur_pos && cur_pos < sp.prompt_end)) continue;          // (ii)
                const size_t ov_lo = std::max(sp.prompt_start, c.start_prompt_idx);
                const size_t ov_hi = std::min(sp.prompt_end, c.next_prompt_idx);
                if (ov_hi > ov_lo && (ov_hi - ov_lo) >= kPromptEchoWarnTokens) ++recopy;         // (iii)
            }
            const int need_recopy = std::max(live_ge256, 2);
            if (live_ge256 > 0 && recopy >= need_recopy) {
                prompt_echo_hard_stop_ = true;
                return;
            }
        }

        // Condition (c): full verbatim echo of last user message starting within first 32
        // content tokens, covering >= max(1024, 90% of last user message), outside a code
        // fence, and without copy intent.
        if (!echo_copy_intent_ && !c.ever_in_fence && !in_code_fence_ &&
            echo_last_user_end_ > echo_last_user_start_ &&
            c.start_content_tok <= kPromptEchoStartMaxContentTok &&
            c.start_prompt_idx >= echo_last_user_start_ &&
            c.start_prompt_idx <= echo_last_user_start_ + 16) {
            const size_t user_len = echo_last_user_end_ - echo_last_user_start_;
            const size_t need = std::max<size_t>(
                kPromptEchoFullMinTokens, (user_len * 90u + 99u) / 100u);
            if (c.matched_len >= need) {
                prompt_echo_hard_stop_ = true;
            }
        }
    }

    void observe_prompt_echo_token(int64_t tok) noexcept {
        if (echo_anchors_.empty() || prompt_echo_hard_stop_) return;

        // 1. Advance active cursors (compaction keeps only the ones that matched this token).
        size_t w = 0;
        for (size_t i = 0; i < echo_cursors_.size(); ++i) {
            EchoCursor& c = echo_cursors_[i];
            if (c.next_prompt_idx < echo_prompt_toks_.size() &&
                echo_prompt_toks_[c.next_prompt_idx] == tok) {
                if (!c.crossed_boundary &&
                    std::binary_search(echo_boundaries_.begin(), echo_boundaries_.end(), c.next_prompt_idx)) {
                    c.crossed_boundary = true;
                }
                ++c.next_prompt_idx;
                ++c.matched_len;
                if (in_code_fence_) c.ever_in_fence = true;
                echo_cursors_[w++] = c;
            }
        }
        echo_cursors_.resize(w);

        // 1b. Record every >=256-token cursor first (so all spans carry this token's output
        //     end), then run the hard-stop checks (W5 sign-off P1).
        int live_ge256 = 0;
        for (const auto& c : echo_cursors_) {
            if (c.matched_len < kPromptEchoWarnTokens) continue;
            ++live_ge256;
            record_echo_span(c);
        }
        for (const auto& c : echo_cursors_) {
            if (c.matched_len < kPromptEchoWarnTokens) continue;
            record_and_check_echo_cursor(c, live_ge256);
            if (prompt_echo_hard_stop_) return;
        }
        if (prompt_echo_hard_stop_) return;
        // 2. Check trailing 16-token anchor against strided prompt anchor map.
        if (count < static_cast<int>(kPromptEchoAnchorLen)) return;
        int64_t tail16[kPromptEchoAnchorLen];
        for (size_t k = 0; k < kPromptEchoAnchorLen; ++k) {
            const int idx = (head + kWindowCap - static_cast<int>(kPromptEchoAnchorLen) + static_cast<int>(k)) % kWindowCap;
            tail16[k] = ring[static_cast<size_t>(idx)];
        }
        const uint64_t h = ThinkLoopDetector::hash_ngram(tail16, static_cast<int>(kPromptEchoAnchorLen));
        const auto it = echo_anchors_.find(h);
        if (it == echo_anchors_.end()) return;

        for (size_t p : it->second) {
            const size_t next_p = p + kPromptEchoAnchorLen;
            // Skip if an existing cursor is already tracking this exact alignment.
            bool dup = false;
            for (const auto& c : echo_cursors_) {
                if (c.next_prompt_idx == next_p) { dup = true; break; }
            }
            if (dup) continue;
            // Exact verification of all 16 anchor tokens (zero hash-collision false positives).
            bool match = true;
            for (size_t k = 0; k < kPromptEchoAnchorLen; ++k) {
                if (echo_prompt_toks_[p + k] != tail16[k]) { match = false; break; }
            }
            if (!match) continue;
            if (echo_cursors_.size() >= 16) break;

            // Backward-extend up to 15 tokens into the ring to recover exact match start.
            size_t back = 0;
            const size_t max_back = std::min<size_t>(
                std::min<size_t>(p, kPromptEchoAnchorStride - 1),
                static_cast<size_t>(count) - kPromptEchoAnchorLen);
            while (back < max_back) {
                const int ring_off = (head + kWindowCap - static_cast<int>(kPromptEchoAnchorLen + back + 1)) % kWindowCap;
                if (ring[static_cast<size_t>(ring_off)] == echo_prompt_toks_[p - back - 1]) {
                    ++back;
                } else {
                    break;
                }
            }
            const size_t start_p = p - back;
            const size_t mlen = kPromptEchoAnchorLen + back;
            EchoCursor nc;
            nc.start_prompt_idx = start_p;
            nc.next_prompt_idx = next_p;
            nc.matched_len = mlen;
            nc.start_content_tok = (tokens_seen >= static_cast<int64_t>(mlen))
                ? (tokens_seen - static_cast<int64_t>(mlen))
                : 0;
            nc.ever_in_fence = in_code_fence_;
            nc.crossed_boundary = range_crosses_boundary(start_p, next_p);
            nc.cursor_id = echo_next_cursor_id_++;
            echo_cursors_.push_back(nc);
        }
    }
};

struct PersistentVerifyController {
    static constexpr size_t kThinkTailCap = 2048;
    static constexpr int kDefaultMaxContinuousNudges = 6;
    static constexpr int kDefaultMaxToolNudges = 3;
    static constexpr int kMaxToolNudgesCap = 32; // request clamp for persistent_tool_nudges [0, 32]
    static constexpr size_t kSegmentDigestCap = 4;
    static constexpr int kMinInterNudgeTokens = 16;
    static constexpr size_t kMinInterNudgeNonWsBytes = 24;
    static constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
    static constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

    struct SegmentDigest {
        uint64_t text_hash = kFnv1aOffsetBasis;
        uint64_t tok_hash = kFnv1aOffsetBasis;
        size_t non_ws_bytes = 0;
        int tokens = 0;
        bool has_text = false;
    };

    static void fnv1a_byte(uint64_t& h, uint8_t b) noexcept {
        h ^= static_cast<uint64_t>(b);
        h *= kFnv1aPrime;
    }

    static void fnv1a_i64(uint64_t& h, int64_t v) noexcept {
        const uint64_t u = static_cast<uint64_t>(v);
        for (int shift = 0; shift < 64; shift += 8) {
            fnv1a_byte(h, static_cast<uint8_t>((u >> shift) & 0xFFu));
        }
    }

    enum class ThinkPhase : uint8_t {
        AwaitOpen = 0, // Before [THINK] (leading whitespace tolerated — NEVER kills controller)
        Thinking  = 1, // Inside [THINK]..[/THINK]
        Closed    = 2, // Absorbing post-[/THINK] state (disables verifier for rest of turn)
    };

    bool continuous = false;
    bool has_active_tools = false;
    bool disabled_for_turn = false;
    ThinkPhase think_phase = ThinkPhase::AwaitOpen;
    // W5-PersistV3 / Astra-H2 cue-off safety: set ONLY when NEFON_PERSIST_MAX_NUDGES=0 or
    // when PERSIST v3 has valid features and active exit ready. persistent_tool_nudges==0
    // ONLY caps tool-active turns via effective_tool_nudge_cap(), NEVER text-only turns.
    bool cues_suppressed = false;
    uint64_t cues_requested = 0;
    uint64_t cues_started = 0;
    uint64_t cues_completed = 0;
    uint64_t cues_interrupted = 0;
    uint64_t tool_peek_attempts = 0;
    uint64_t tool_peek_bypasses = 0;
    uint64_t tool_peek_fallbacks = 0;
    bool cue_request_pending_ = false;
    int passes_remaining = 0;
    int passes_used = 0;
    int max_checks = 8;
    int max_continuous_nudges = kDefaultMaxContinuousNudges;
    int max_tool_nudges = kDefaultMaxToolNudges;
    int min_headroom = 256;
    int64_t think_close_id = 35;
    std::vector<int64_t> cue_ids;

    // Wall-clock deadline and periodic reminder (0.0 = disabled)
    double timeout_s = 0.0;
    double clock_interval_s = 0.0;
    double next_clock_reminder_s = 0.0;
    std::chrono::steady_clock::time_point start_time{};
    bool clock_started = false;

    // Model thinking text emitted after the last injected cue
    std::string think_tail;
    size_t since_last_cue_chars = 0;
    bool in_cue_injection = false;

    // O(1) inter-nudge repetition guard (catches arbitrary period lengths)
    std::array<SegmentDigest, kSegmentDigestCap> recent_segment_digests{};
    size_t segment_digest_head = 0;
    size_t segment_digest_count = 0;
    SegmentDigest current_segment{};
    int consecutive_short_or_repeat_nudges = 0;

    // Zero-allocation degenerate loop guard
    bool anti_loop_enabled = false;
    ThinkLoopDetector loop_detector;

    // P1 telemetry: the request carried a client tool-exhaustion signal (Studio
    // "[STUDIO NOTICE: Tool budget" in a latest tool message, or tool_choice=="none"), so
    // the verifier runs with the no-tool cue even when a tool schema is attached.
    bool tools_budget_notice = false;

    // P2 (Opus Packet #8): verbatim cue-echo hard stop. cue_text holds the exact cue string
    // configured for this turn (default or custom). When the model's thinking echoes
    // >= kCueEchoWindow contiguous chars of it without a goal-met marker at the tail, the
    // verifier disarms ("cue_echo") instead of injecting the cue again — injecting into an
    // echoing model is what fed the 2026-12-23 persist echo-loop.
    std::string cue_text;
    static constexpr size_t kCueEchoWindow = 48;

    // P3/B1 (Opus Packet #8 + Opus Window #1) + B3 (Opus Window #2 P2)
    // + Audit2b re-audit P1:
    // content-phase degenerate-loop guard (persistent mode only). The
    // think-phase loop_detector never sees answer tokens, so a model that moves
    // the echo loop into the visible content phase previously generated until
    // max_tokens. B1 refined the stop rule to window-coverage semantics (see
    // PersistentContentLoopGuard): structured output below the lexical gate is
    // no longer cut, tool-call streams suspend the guard, and cue/notice echo
    // text still hard-stops. B3: Unicode letters count toward the lexical
    // density (non-ASCII loops now stop). Audit2b re-audit P1: repeat detection
    // uses RAW token ids — the B3 digit-run normalization was reverted, so
    // counter loops and other digit-varying periodic content (logs, SQL
    // inserts, figures) are NOT cut (a missed counter loop is acceptable, a
    // false cut of valid output is not); identical JSON rows with
    // alphabetic keys at >= 300‰ letter ratio still satisfy both thresholds
    // and stop after the sustained window (documented behavior). The guard
    // never consults prompt n-grams, so the old prompt-quote raise bypass
    // (raise=false) is inherent.
    bool content_anti_loop_enabled = false;
    PersistentContentLoopGuard content_loop_guard;
    static constexpr int kContentAntiLoopMinTokens = PersistentContentLoopGuard::kMinTokensWarmup;
    static constexpr int kContentAntiLoopMinRepeats = PersistentContentLoopGuard::kMinRepeats;
    static constexpr int kContentAntiLoopCheckEvery = PersistentContentLoopGuard::kCheckEvery;

    // Telemetry
    std::string stop_reason;
    double elapsed_s = 0.0;

    int effective_tool_nudge_cap() const noexcept {
        return std::clamp(max_tool_nudges, 0, kMaxToolNudgesCap);
    }

    int effective_max_checks() const noexcept {
        // Astra-H2 Fix #3: gate full cue suppression on cues_suppressed ONLY. max_tool_nudges==0
        // MUST NOT zero non-tool turns (they still use max_continuous_nudges); it only caps
        // tool turns via effective_tool_nudge_cap() below.
        if (cues_suppressed) return 0;
        int cap = std::min(std::max(0, max_checks), std::max(0, max_continuous_nudges));
        if (has_active_tools) {
            cap = std::min(cap, effective_tool_nudge_cap());
        }
        return cap;
    }

    void disable_for_turn(const char* reason = "disabled") noexcept {
        disabled_for_turn = true;
        passes_remaining = 0;
        if (stop_reason.empty() && reason && reason[0]) {
            stop_reason = reason;
        }
    }

    // W106 T6: unwind a pending cue request created by should_intercept() when a 1-token
    // peek (or speculative verify batch lookahead) proves [/THINK] leads straight into
    // [TOOL_CALLS] on an active-tool turn.
    void cancel_pending_cue_for_tool_call() noexcept {
        if (cue_request_pending_) {
            cue_request_pending_ = false;
            if (cues_requested > 0) --cues_requested;
        }
        ++tool_peek_bypasses;
        disable_for_turn("tool_call_bypass");
    }

    // Explicit 3-state machine: AwaitOpen -> Thinking -> Closed.
    // ONLY the Thinking -> Closed edge (or explicit non-whitespace direct answer skipping [THINK])
    // disables the controller — leading whitespace before [THINK] stays in AwaitOpen and MUST NEVER
    // kill persistent mode or its mid-think timeout. Closed is absorbing.
    void observe_think_phase(bool in_think) noexcept {
        if (think_phase == ThinkPhase::AwaitOpen) {
            if (in_think) {
                think_phase = ThinkPhase::Thinking;
            }
            return;
        }
        if (think_phase == ThinkPhase::Thinking) {
            if (!in_think) {
                think_phase = ThinkPhase::Closed;
                if (!disabled_for_turn) {
                    disable_for_turn("think_closed");
                }
            }
            return;
        }
    }

    void observe_think_phase(bool in_think, std::string_view piece) noexcept {
        if (think_phase == ThinkPhase::AwaitOpen) {
            if (in_think) {
                think_phase = ThinkPhase::Thinking;
                return;
            }
            for (char c : piece) {
                if (!std::isspace(static_cast<unsigned char>(c))) {
                    think_phase = ThinkPhase::Closed;
                    if (!disabled_for_turn) {
                        disable_for_turn("think_skipped");
                    }
                    return;
                }
            }
            return;
        }
        observe_think_phase(in_think);
    }

    void reset_current_segment() noexcept {
        current_segment = SegmentDigest{};
    }

    void record_current_segment_digest() noexcept {
        recent_segment_digests[segment_digest_head] = current_segment;
        segment_digest_head = (segment_digest_head + 1) % kSegmentDigestCap;
        if (segment_digest_count < kSegmentDigestCap) {
            ++segment_digest_count;
        }
        reset_current_segment();
    }

    bool current_segment_is_near_empty() const noexcept {
        if (current_segment.tokens == 0) return true;
        if (current_segment.has_text) {
            if (current_segment.non_ws_bytes == 0) return true;
            return current_segment.tokens < kMinInterNudgeTokens &&
                   current_segment.non_ws_bytes < kMinInterNudgeNonWsBytes;
        }
        return current_segment.tokens < kMinInterNudgeTokens;
    }

    bool current_segment_matches_recent() const noexcept {
        if (segment_digest_count == 0 || current_segment.tokens == 0) return false;
        if (current_segment.has_text && current_segment.non_ws_bytes == 0) return false;
        for (size_t i = 0; i < segment_digest_count; ++i) {
            const SegmentDigest& prev = recent_segment_digests[i];
            if (prev.tokens == 0) continue;
            if (current_segment.has_text && prev.has_text) {
                if (prev.non_ws_bytes > 0 &&
                    current_segment.non_ws_bytes == prev.non_ws_bytes &&
                    current_segment.text_hash == prev.text_hash) {
                    return true;
                }
            } else if (!current_segment.has_text && !prev.has_text) {
                if (current_segment.tokens == prev.tokens &&
                    current_segment.tok_hash == prev.tok_hash) {
                    return true;
                }
            }
        }
        return false;
    }

    bool active() const noexcept {
        if (disabled_for_turn || think_phase == ThinkPhase::Closed || cue_ids.empty() || think_close_id < 0) return false;
        if (has_active_tools && passes_used >= effective_tool_nudge_cap()) return false;
        return continuous ? (passes_used < effective_max_checks()) : (passes_remaining > 0);
    }

    void start_clock(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        start_time = now;
        clock_started = true;
        elapsed_s = 0.0;
        next_clock_reminder_s = (clock_interval_s > 0.0) ? clock_interval_s : 0.0;
    }

    double update_elapsed(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (!clock_started) return elapsed_s;
        const double dt = std::chrono::duration<double>(now - start_time).count();
        elapsed_s = (dt > 0.0) ? dt : 0.0;
        return elapsed_s;
    }

    bool deadline_exceeded(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (timeout_s <= 0.0 || !clock_started) return false;
        return update_elapsed(now) >= timeout_s;
    }

    bool clock_reminder_due(
        bool in_think,
        const std::string& last_piece,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept
    {
        if (disabled_for_turn || !in_think || clock_interval_s <= 0.0 || !clock_started) return false;
        const double el = update_elapsed(now);
        if (timeout_s > 0.0 && el >= timeout_s) return false;
        if (el < next_clock_reminder_s) return false;
        return !last_piece.empty() && last_piece.back() == '\n';
    }

    std::string peek_clock_reminder_text() const {
        if (timeout_s > 0.0) {
            const long long rem_s = std::max(0LL, static_cast<long long>(std::llround(timeout_s - elapsed_s)));
            return "[Time remaining: " + std::to_string(rem_s) + "s]\n";
        }
        const long long el_s = std::max(0LL, static_cast<long long>(std::llround(elapsed_s)));
        return "[Elapsed thinking time: " + std::to_string(el_s) + "s]\n";
    }

    void advance_clock_reminder() noexcept {
        while (next_clock_reminder_s <= elapsed_s && clock_interval_s > 0.0) {
            next_clock_reminder_s += clock_interval_s;
        }
    }

    std::string consume_clock_reminder_text() {
        advance_clock_reminder();
        return peek_clock_reminder_text();
    }

    void observe_think_token(int64_t tok_id, const std::string& piece, int64_t think_open_id) {
        if (in_cue_injection || disabled_for_turn) return;
        if (tok_id == think_open_id || tok_id == think_close_id) return;
        loop_detector.push(tok_id);
        ++current_segment.tokens;
        fnv1a_i64(current_segment.tok_hash, tok_id);
        if (!piece.empty()) {
            current_segment.has_text = true;
            for (unsigned char ch : piece) {
                if (!std::isspace(ch)) {
                    fnv1a_byte(current_segment.text_hash, ch);
                    ++current_segment.non_ws_bytes;
                }
            }
            think_tail += piece;
            since_last_cue_chars += piece.size();
            if (think_tail.size() > kThinkTailCap) {
                think_tail.erase(0, think_tail.size() - kThinkTailCap);
            }
        }
    }

    // P2: true when think_tail contains a verbatim >= kCueEchoWindow-char window of the
    // configured cue. Bounded scan that runs only at [/THINK] interception points; no
    // allocation (std::string::find (const char*, pos, count) overload).
    bool think_tail_echoes_cue() const noexcept
    {
        if (cue_text.size() < kCueEchoWindow || think_tail.size() < kCueEchoWindow) return false;
        for (size_t i = 0; i + kCueEchoWindow <= cue_text.size(); ++i) {
            if (think_tail.find(cue_text.data() + i, 0, kCueEchoWindow) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    // P3/B1: feed one answer-phase (post-[/THINK]) token into the content loop guard.
    // `piece` is the token's decoded text: it feeds the tool-call marker latch
    // (never cut inside a tool call).
    void observe_content_token(int64_t tok_id, const std::string& piece = {}) noexcept
    {
        if (!content_anti_loop_enabled) return;
        content_loop_guard.observe(tok_id, piece);
    }

    // P3/B1: check-point query — true when the content phase has degenerated into a
    // loop per the PersistentContentLoopGuard rule. Callers check at most every
    // kContentAntiLoopCheckEvery content tokens. `recent_content_text` is the recent
    // decoded content tail feeding the cue/notice echo prong (empty disables it).
    bool content_loop_detected(const std::string& recent_content_text = {}) noexcept
    {
        if (!content_anti_loop_enabled) return false;
        return content_loop_guard.check(recent_content_text);
    }

    bool should_force_close_mid_think(
        bool in_think,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept
    {
        if (disabled_for_turn || think_phase == ThinkPhase::Closed || !in_think) return false;
        if (think_phase == ThinkPhase::AwaitOpen) {
            think_phase = ThinkPhase::Thinking;
        }
        if (deadline_exceeded(now)) {
            if (stop_reason.empty()) stop_reason = "deadline_exceeded";
            return true;
        }
        if ((continuous || anti_loop_enabled) && loop_detector.is_looping()) {
            if (stop_reason.empty()) stop_reason = "anti_loop";
            disabled_for_turn = true;
            return true;
        }
        return false;
    }

    static bool has_raw_tool_markup_in_think_tail(const std::string& tail) noexcept {
        return tail.find("</parameter>") != std::string::npos ||
               tail.find("</invoke>") != std::string::npos ||
               tail.find("<invoke") != std::string::npos ||
               tail.find("<function=") != std::string::npos ||
               tail.find("<tool_call") != std::string::npos ||
               tail.find("</tool_call>") != std::string::npos ||
               tail.find("[TOOL_CALLS]") != std::string::npos;
    }

    // Unified decision gate for BOTH fixed-pass (persistent_verify_passes > 0) and continuous mode.
    // Order: Cancel -> Absolute Deadline -> Answer Reserve -> Loop/Tool Guard -> Goal Marker -> Optional Pass.
    bool should_intercept(
        bool in_think,
        int64_t candidate_tok,
        int remaining_output_budget,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now(),
        bool cancelled = false) noexcept
    {
        if (disabled_for_turn || think_phase == ThinkPhase::Closed) return false;
        if (!in_think || candidate_tok != think_close_id) return false;
        if (think_phase == ThinkPhase::AwaitOpen) {
            think_phase = ThinkPhase::Thinking;
        }
        if (cue_ids.empty() || think_close_id < 0) return false;
        if (cues_suppressed) return false; // never inject a cue (no side effects)

        // 1. Cancel
        if (cancelled) {
            disable_for_turn("cancelled");
            return false;
        }
        // 2. Absolute Deadline (applies to BOTH fixed-pass and continuous mode; 0 cues after T)
        if (deadline_exceeded(now)) {
            if (stop_reason.empty()) stop_reason = "deadline_exceeded";
            return false;
        }
        // 3. Answer Reserve (Headroom)
        const int need = static_cast<int>(cue_ids.size()) + std::max(64, min_headroom);
        if (remaining_output_budget < need) {
            if (stop_reason.empty()) stop_reason = "headroom";
            return false;
        }
        // 4. Loop / Tool Guard
        if (has_raw_tool_markup_in_think_tail(think_tail)) {
            disable_for_turn("tool_xml_in_think");
            return false;
        }
        // Verbatim cue-echo hard stop (evaluated before goal-met checks).
        if (think_tail_echoes_cue()) {
            disable_for_turn("cue_echo");
            return false;
        }
        if (has_active_tools && effective_tool_nudge_cap() <= 0) {
            if (stop_reason.empty()) stop_reason = "active_tools_round";
            return false;
        }
        if (loop_detector.is_looping()) {
            if (stop_reason.empty()) stop_reason = "anti_loop";
            disabled_for_turn = true;
            return false;
        }
        // Inter-nudge repetition / near-empty guard (preserve goal_met priority for short [VERIFIED]).
        if (passes_used > 0 && segment_digest_count > 0) {
            if (continuous && has_persistent_goal_met_marker(think_tail)) {
                stop_reason = "goal_met";
                return false;
            }
            if (current_segment_matches_recent()) {
                ++consecutive_short_or_repeat_nudges;
                stop_reason = "inter_nudge_repeat";
                disabled_for_turn = true;
                return false;
            }
            if (current_segment_is_near_empty()) {
                ++consecutive_short_or_repeat_nudges;
                stop_reason = "inter_nudge_short";
                disabled_for_turn = true;
                return false;
            }
        }
        // 5. Goal Marker (continuous mode exits on pre-cue or post-cue [VERIFIED]/[GOAL_MET])
        if (continuous && has_persistent_goal_met_marker(think_tail)) {
            stop_reason = "goal_met";
            return false;
        }
        // 6. Optional Pass
        if (has_active_tools && passes_used >= effective_tool_nudge_cap()) {
            if (stop_reason.empty()) stop_reason = "max_checks";
            return false;
        }
        if (!continuous) {
            if (passes_remaining <= 0) {
                if (passes_used > 0 && stop_reason.empty()) stop_reason = "fixed_passes";
                return false;
            }
        } else {
            const int eff_max = effective_max_checks();
            if (passes_used >= eff_max) {
                if (stop_reason.empty()) {
                    stop_reason = (has_active_tools && effective_tool_nudge_cap() <= 0)
                        ? "active_tools_round"
                        : "max_checks";
                }
                return false;
            }
        }
        stop_reason.clear();
        if (!cue_request_pending_) {
            ++cues_requested;
            cue_request_pending_ = true;
        }
        return true;
    }

    template <typename EngineT, typename EvalFn, typename EmitFn, typename CancelFn>
    bool inject_cue(
        EngineT& engine,
        int64_t& next_tok,
        int ctx_cap,
        EvalFn&& eval_next,
        EmitFn&& emit_one,
        CancelFn&& cancel_fn)
    {
        if (!active()) {
            cue_request_pending_ = false;
            return true;
        }
        if (!cue_request_pending_) {
            ++cues_requested;
        }
        cue_request_pending_ = false;

        if (cancel_fn()) {
            ++cues_interrupted;
            disable_for_turn("cancelled");
            return false;
        }
        if (deadline_exceeded()) {
            ++cues_interrupted;
            if (stop_reason.empty()) stop_reason = "deadline_exceeded";
            return false;
        }

        ++cues_started;
        if (!continuous) --passes_remaining;
        ++passes_used;
        record_current_segment_digest();
        think_tail.clear();
        since_last_cue_chars = 0;

        struct CueFlagGuard {
            bool& flag;
            ~CueFlagGuard() noexcept { flag = false; }
        } guard{in_cue_injection};
        in_cue_injection = true;

        for (size_t i = 0; i < cue_ids.size(); ++i) {
            if (cancel_fn()) {
                ++cues_interrupted;
                disable_for_turn("cancelled");
                return false;
            }
            if (engine.current_seq_len() >= ctx_cap) {
                ++cues_interrupted;
                return false;
            }
            const int64_t ctok = cue_ids[i];
            if (!emit_one(ctok)) {
                ++cues_interrupted;
                return false;
            }
            const int cur_pos = engine.current_seq_len();
            const bool is_last = (i + 1 == cue_ids.size());
            next_tok = eval_next(ctok, cur_pos, is_last);
        }
        ++cues_completed;
        return true;
    }

    template <typename EngineT, typename EvalFn, typename EmitFn>
    bool inject_cue(
        EngineT& engine,
        int64_t& next_tok,
        int ctx_cap,
        EvalFn&& eval_next,
        EmitFn&& emit_one)
    {
        return inject_cue(
            engine, next_tok, ctx_cap,
            std::forward<EvalFn>(eval_next),
            std::forward<EmitFn>(emit_one),
            []() noexcept { return false; });
    }

    template <typename EngineT, typename EvalFn, typename EmitFn>
    bool inject_inline_after_emitted(
        EngineT& engine,
        int64_t& pending,
        int ctx_cap,
        const std::vector<int64_t>& inline_ids,
        EvalFn&& eval_next,
        EmitFn&& emit_one)
    {
        if (inline_ids.empty()) return true;
        const int p0 = engine.current_seq_len();
        if (p0 + static_cast<int>(inline_ids.size()) + 1 >= ctx_cap) return false;

        struct CueFlagGuard {
            bool& flag;
            ~CueFlagGuard() noexcept { flag = false; }
        } guard{in_cue_injection};
        in_cue_injection = true;

        // `pending` was already emitted into output history but not yet evaluated by the engine.
        (void)eval_next(pending, p0, false);
        for (size_t i = 0; i < inline_ids.size(); ++i) {
            const int64_t rtok = inline_ids[i];
            if (!emit_one(rtok)) return false;
            const int cur_pos = engine.current_seq_len();
            if (cur_pos >= ctx_cap) return false;
            const bool is_last = (i + 1 == inline_ids.size());
            pending = eval_next(rtok, cur_pos, is_last);
        }
        return true;
    }
};

inline int resolve_persistent_max_nudges_from_env() noexcept {
    const char* s = hf::env::get("NEFON_PERSISTENT_MAX_NUDGES");
    if (!s || !s[0]) return PersistentVerifyController::kDefaultMaxContinuousNudges;
    int v = 0;
    bool any = false;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return PersistentVerifyController::kDefaultMaxContinuousNudges;
        any = true;
        v = std::min(32, v * 10 + (*p - '0'));
    }
    return any ? v : PersistentVerifyController::kDefaultMaxContinuousNudges;
}

// W106 T6 / W108-I: multi-token whitespace-tolerant tool-turn peek bypass for persistent
// verification on active-tool turns. Default ON ("1"); "0"/"off"/"false"/"no" (case-insensitive)
// disables. Zero-allocation parse.
inline constexpr int kMaxPersistentToolPeekWsTokens = 3;
inline constexpr int kMaxPersistentToolPeekTokens = 1 + kMaxPersistentToolPeekWsTokens;

inline constexpr int persistent_tool_peek_max_ws(
    int remaining_output_budget, int ctx_remaining) noexcept
{
    const int avail = (remaining_output_budget < ctx_remaining)
        ? remaining_output_budget
        : ctx_remaining;
    const int ws = avail - 2;
    if (ws <= 0) return 0;
    return (ws > kMaxPersistentToolPeekWsTokens) ? kMaxPersistentToolPeekWsTokens : ws;
}

inline bool resolve_persistent_tool_peek_from_env() noexcept {
    const char* s = hf::env::get("NEFON_PERSISTENT_TOOL_PEEK");
    if (!s || !s[0]) return true;
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return !(equals("0") || equals("off") || equals("false") || equals("no"));
}

inline bool is_pure_ascii_ws_piece(std::string_view piece) noexcept {
    if (piece.empty()) return false;
    for (char ch : piece) {
        if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') return false;
    }
    return true;
}

enum class PersistentToolPeekOutcome : uint8_t {
    BypassToolCall = 0,
    InjectVerify   = 1,
    NotAvailable   = 2,
};

struct PersistentToolPeekResult {
    PersistentToolPeekOutcome outcome = PersistentToolPeekOutcome::NotAvailable;
    // [0..n_peek_tokens-1]: tokens predicted after [/THINK] (0..kMaxPersistentToolPeekWsTokens ws + final tok).
    int64_t peek_tokens[kMaxPersistentToolPeekTokens] = {-1, -1, -1, -1};
    int n_peek_tokens = 0;             // 0..kMaxPersistentToolPeekTokens
    int n_engine_advanced = 0;         // 0 (not committed), or 1..kMaxPersistentToolPeekTokens (committed [/THINK] + ws)
    const char* reason = "";           // diagnostic tag: tool_calls | non_tool_tok | ws_limit_exceeded | begin_failed | step_failed
};

inline bool persistent_tool_peek_eligible(
    bool tool_peek_enabled,
    bool persistent_enabled,
    const PersistentVerifyController& ctrl,
    int64_t think_close_id,
    int64_t tool_calls_id,
    int64_t candidate_tok,
    int remaining_output_budget,
    int ctx_remaining,
    bool force_tool_active = false,
    bool has_grammar = false) noexcept
{
    return tool_peek_enabled &&
           persistent_enabled &&
           ctrl.has_active_tools &&
           !ctrl.disabled_for_turn &&
           !ctrl.cues_suppressed &&
           !force_tool_active &&
           !has_grammar &&
           think_close_id >= 0 &&
           tool_calls_id >= 0 &&
           candidate_tok == think_close_id &&
           remaining_output_budget >= 2 &&
           ctx_remaining >= 2;
}

enum class VerifyBatchToolPeek : uint8_t {
    InjectVerify   = 0,
    BypassToolCall = 1,
    NeedEnginePeek = 2,
};

// Inspect already-verified tokens in a speculative verify batch right after [/THINK] at
// `think_close_idx` (with ZERO extra forward pass). Allows up to `max_ws_tokens`
// (clamped [0, kMaxPersistentToolPeekWsTokens]) pure ASCII whitespace tokens before [TOOL_CALLS].
template <typename TokIdT, typename DecodeOneFn>
inline VerifyBatchToolPeek classify_verify_batch_tool_peek(
    const TokIdT* accepted,
    int n_accepted,
    int think_close_idx,
    int64_t bonus_tok,
    int64_t tool_calls_id,
    int max_ws_tokens,
    DecodeOneFn&& decode_one)
{
    auto fetch_at = [&](int idx, int64_t& out_tok) noexcept -> bool {
        if (accepted && idx >= 0 && idx < n_accepted) {
            out_tok = static_cast<int64_t>(accepted[idx]);
            return out_tok >= 0;
        }
        if (idx == n_accepted && bonus_tok >= 0) {
            out_tok = bonus_tok;
            return true;
        }
        return false;
    };

    const int eff_ws = std::clamp(max_ws_tokens, 0, kMaxPersistentToolPeekWsTokens);
    for (int step = 0; step <= eff_ws; ++step) {
        int64_t tok = -1;
        if (!fetch_at(think_close_idx + 1 + step, tok)) {
            return VerifyBatchToolPeek::NeedEnginePeek;
        }
        if (tok == tool_calls_id) {
            return VerifyBatchToolPeek::BypassToolCall;
        }
        if (step < eff_ws && is_pure_ascii_ws_piece(decode_one(tok))) {
            continue;
        }
        return VerifyBatchToolPeek::InjectVerify;
    }
    return VerifyBatchToolPeek::InjectVerify;
}

template <typename TokIdT, typename DecodeOneFn>
inline VerifyBatchToolPeek classify_verify_batch_tool_peek(
    const TokIdT* accepted,
    int n_accepted,
    int think_close_idx,
    int64_t bonus_tok,
    int64_t tool_calls_id,
    bool allow_ws_peek,
    DecodeOneFn&& decode_one)
{
    return classify_verify_batch_tool_peek(
        accepted, n_accepted, think_close_idx, bonus_tok, tool_calls_id,
        allow_ws_peek ? kMaxPersistentToolPeekWsTokens : 0,
        std::forward<DecodeOneFn>(decode_one));
}

// Execute a transactional peek past [/THINK], skipping up to `max_ws_tokens`
// (clamped [0, kMaxPersistentToolPeekWsTokens]) consecutive pure ASCII whitespace tokens.
// Commits in-place (zero rollback, zero extra forward pass) iff [TOOL_CALLS] follows; otherwise
// rolls back cleanly to the exact pre-[/THINK] snapshot state.
// If begin_tool_peek fails with eff_ws > 0 (e.g. tight hot-VRAM / seq_len boundary), retries once
// with max_peek_tokens=1 so a direct [/THINK]->[TOOL_CALLS] turn is never missed.
template <typename EngineT, typename PeekStepFn, typename DecodeOneFn>
inline PersistentToolPeekResult execute_persistent_tool_peek(
    EngineT& engine,
    int64_t think_close_id,
    int64_t tool_calls_id,
    int max_ws_tokens,
    PeekStepFn&& peek_step,
    DecodeOneFn&& decode_one)
{
    PersistentToolPeekResult out{};
    int eff_ws = std::clamp(max_ws_tokens, 0, kMaxPersistentToolPeekWsTokens);
    typename EngineT::ToolPeekSnapshot snap{};
    if (!engine.begin_tool_peek(snap, 1 + eff_ws)) {
        if (eff_ws > 0) {
            eff_ws = 0;
            if (!engine.begin_tool_peek(snap, 1)) {
                out.reason = "begin_failed";
                return out;
            }
        } else {
            out.reason = "begin_failed";
            return out;
        }
    }

    int64_t committed[kMaxPersistentToolPeekTokens] = {};
    int64_t in_tok = think_close_id;
    for (int step = 0; step <= eff_ws; ++step) {
        committed[step] = in_tok;
        int64_t tok = -1;
        if (!peek_step(step, in_tok, tok) || tok < 0) {
            engine.rollback_tool_peek(snap);
            out.outcome = PersistentToolPeekOutcome::NotAvailable;
            out.n_engine_advanced = 0;
            out.reason = "step_failed";
            return out;
        }
        out.peek_tokens[step] = tok;
        out.n_peek_tokens = step + 1;
        if (tok == tool_calls_id) {
            engine.commit_tool_peek(snap, committed, step + 1);
            out.outcome = PersistentToolPeekOutcome::BypassToolCall;
            out.n_engine_advanced = step + 1;
            out.reason = "tool_calls";
            return out;
        }
        const bool is_ws = is_pure_ascii_ws_piece(decode_one(tok));
        if (step < eff_ws && is_ws) {
            in_tok = tok;
            continue;
        }
        engine.rollback_tool_peek(snap);
        out.outcome = PersistentToolPeekOutcome::InjectVerify;
        out.n_engine_advanced = 0;
        out.reason = is_ws ? "ws_limit_exceeded" : "non_tool_tok";
        return out;
    }

    engine.rollback_tool_peek(snap);
    out.outcome = PersistentToolPeekOutcome::InjectVerify;
    out.n_engine_advanced = 0;
    out.reason = "ws_limit_exceeded";
    return out;
}

template <typename EngineT, typename PeekStepFn, typename DecodeOneFn>
inline PersistentToolPeekResult execute_persistent_tool_peek(
    EngineT& engine,
    int64_t think_close_id,
    int64_t tool_calls_id,
    bool allow_ws_peek,
    PeekStepFn&& peek_step,
    DecodeOneFn&& decode_one)
{
    return execute_persistent_tool_peek(
        engine, think_close_id, tool_calls_id,
        allow_ws_peek ? kMaxPersistentToolPeekWsTokens : 0,
        std::forward<PeekStepFn>(peek_step),
        std::forward<DecodeOneFn>(decode_one));
}

// P3 (Opus Packet #8): legacy content-phase anti-loop gate. Default ON;
// "0"/"off"/"false" (case-insensitive) disables. Zero-allocation parse.
inline bool resolve_persistent_content_anti_loop_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_PERSISTENT_CONTENT_ANTI_LOOP");
    if (!s || !s[0]) return true;
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return !(equals("0") || equals("off") || equals("false"));
}

// PR 3: Universal content-phase anti-loop gate across ALL effort tiers
// (none/low/high/max/persist). Controlled by NEFON_CONTENT_LOOP_GUARD (default 1);
// when unset, honors legacy NEFON_PERSISTENT_CONTENT_ANTI_LOOP=0 if set.
inline bool resolve_content_loop_guard_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_CONTENT_LOOP_GUARD");
    if (!s || !s[0]) {
        return resolve_persistent_content_anti_loop_from_env();
    }
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return !(equals("0") || equals("off") || equals("false"));
}

// W106 T12: SSE queue-wait heartbeat interval in seconds (0 disables; default 15, clamped [0, 300]).
inline int resolve_sse_queue_keepalive_s_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_SSE_QUEUE_KEEPALIVE_S");
    if (!s || s[0] == '\0') return 15;
    char* end = nullptr;
    const long parsed = std::strtol(s, &end, 10);
    if (end == s) return 15;
    if (parsed <= 0) return 0;
    return static_cast<int>(std::min<long>(parsed, 300));
}

// W106 T12: Whitespace-normalized repeating-cycle hard loop-breaker (default 1).
inline bool resolve_content_loop_ws_norm_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_CONTENT_LOOP_WS_NORM");
    if (!s || !s[0]) return true;
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return !(equals("0") || equals("off") || equals("false"));
}

// W109 Opus: mutated-suffix / short-motif runaway hard loop-breaker (default 1).
inline bool resolve_content_loop_mutated_suffix_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_CONTENT_LOOP_MUTATED_SUFFIX");
    if (!s || !s[0]) return true;
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return !(equals("0") || equals("off") || equals("false"));
}

// Wave-97: opt-in SpecSplice-K12 closing the K in [4..15] dead zone (default 0, max_k=12).
inline bool resolve_specsplice_k12_from_env() noexcept
{
    return ::hf::nemochonk::specsplice_k12::parse_bool_env(hf::env::get("NEFON_SPECSPLICE_K12"));
}

inline int resolve_specsplice_max_k_from_env() noexcept
{
    return ::hf::nemochonk::specsplice_k12::parse_max_k_env(hf::env::get("NEFON_SPECSPLICE_MAX_K"));
}

// Wave-96 T3: opt-in SA-HCB 3-layer 0.00 ms anti-loop + NoPE-DSA duplicate-cycle span mask (default 0).
inline bool resolve_sa_hcb_antiloop_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_SA_HCB_ANTILOOP");
    if (!s || !s[0]) return false;
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return equals("1") || equals("on") || equals("true") || equals("yes");
}

// Wave-97 T1: opt-in HSR Horizon-Speculative Retrieval & AK5 Host-RAM GDP3 Excision Ring (both default 0).
inline bool resolve_hsr_horizon_spec_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_HSR_HORIZON_SPEC");
    if (!s || !s[0]) return false;
    return s[0] == '1' && s[1] == '\0';
}

inline bool resolve_ak5_gdp3_ring_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_AK5_GDP3_EXCISION_RING");
    if (!s || !s[0]) return false;
    return s[0] == '1' && s[1] == '\0';
}

// Wave-99 Patch 01: Invention AW (SPRT-Latent-Backtrack) + UAM-Tree x WSS-MoE A3B2 (all default OFF).
inline bool resolve_sprt_latent_backtrack_from_env() noexcept
{
    return ::hf::nemochonk::sprt_backtrack::parse_bool_env(
        hf::env::get("NEFON_SPRT_LATENT_BACKTRACK"));
}

inline int resolve_sprt_checkpoint_stride_from_env() noexcept
{
    return ::hf::nemochonk::sprt_backtrack::parse_stride_env(
        hf::env::get("NEFON_SPRT_CHECKPOINT_STRIDE"));
}

inline bool resolve_uam_tree_a3b2_from_env() noexcept
{
    return ::hf::nemochonk::uam_tree::parse_bool_env(
        hf::env::get("NEFON_UAM_TREE_A3B2"));
}

inline void resolve_wss_moe_singleton_from_env(bool& out_enabled, float& out_eps) noexcept
{
    out_enabled = ::hf::nemochonk::uam_tree::parse_bool_env(
        hf::env::get("NEFON_WSS_MOE_SINGLETON_PRUNE"));
    out_eps = ::hf::nemochonk::wss_moe::kWssMoeDefaultSingletonEps;
    if (const char* s = hf::env::get("NEFON_WSS_MOE_SINGLETON_EPS"); s && s[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s && std::isfinite(v)) {
            out_eps = ::hf::nemochonk::wss_moe::clamp_singleton_eps(v);
        }
    }
}

// Wave-100 T2: opt-in APSC-HSR + BLP-Cert & Tri-Stage BP-CTC (all default OFF).
inline bool resolve_hsr_apsc_pipeline_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_HSR_APSC_PIPELINE");
    if (!s || !s[0]) return false;
    return (s[0] == '1' && s[1] == '\0') ||
           std::strcmp(s, "true") == 0 || std::strcmp(s, "on") == 0;
}

inline bool resolve_bp_ctc_enabled_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_PERSISTENT_BP_CTC");
    if (!s || !s[0]) return false;
    return (s[0] == '1' && s[1] == '\0') ||
           std::strcmp(s, "true") == 0 || std::strcmp(s, "on") == 0;
}

inline int resolve_bp_ctc_probe_stride_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_BP_CTC_PROBE_STRIDE");
    if (!s || !s[0]) return hf::nemochonk::bp_ctc::kDefaultProbeStride;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || !end || *end != '\0') return hf::nemochonk::bp_ctc::kDefaultProbeStride;
    return std::clamp(
        static_cast<int>(v),
        hf::nemochonk::bp_ctc::kMinProbeStride,
        hf::nemochonk::bp_ctc::kMaxProbeStride);
}

// Wave-102 Patch 01: opt-in BP-1S deferred logit audit + BP-3 Tekken-v15 safety LUT (all default OFF).
inline bool resolve_bp1s_deferred_audit_from_env() noexcept
{
    return hf::nemochonk::bp1s::parse_bool_env(hf::env::get("NEFON_BP1S_DEFERRED_AUDIT"));
}

inline int resolve_bp1s_min_skip_from_env() noexcept
{
    return hf::nemochonk::bp1s::parse_min_skip_env(hf::env::get("NEFON_BP1S_MIN_SKIP"));
}

inline bool resolve_bp1s_real_exec_from_env() noexcept
{
    return hf::nemochonk::bp1s::parse_bool_env(hf::env::get("NEFON_BP1S_REAL_EXEC"));
}

inline std::string resolve_bp3_tekken_lut_path_from_env()
{
    const char* s = hf::env::get("NEFON_BP3_TEKKEN_LUT_PATH");
    return (s && s[0] != '\0') ? std::string(s) : std::string();
}

inline bool resolve_hsr_eligible_for_request(bool return_logprobs, int top_logprobs) noexcept
{
    return resolve_hsr_horizon_spec_from_env() && !return_logprobs && top_logprobs <= 0;
}

#include "nemochonk_hsr_outer_loop.hpp"

inline bool resolve_hsr_round_eligible(
    bool engine_hsr_eligible,
    bool return_logprobs,
    int  top_logprobs,
    bool specsplice_k12_enabled,
    bool grammar_spec_pack_enabled,
    bool batch_slab_mode,
    bool in_guest_mode,
    bool step_grammar_or_constrained,
    bool deepconf_active,
    bool force_tool_active,
    bool clm_residual_here,
    bool has_penalties_or_bias,
    bool persistent_or_nowait,
    bool think_loop_or_due) noexcept
{
    return hf::nemochonk::hsr::resolve_hsr_round_eligible_gate(
        resolve_hsr_horizon_spec_from_env(),
        engine_hsr_eligible,
        return_logprobs,
        top_logprobs,
        specsplice_k12_enabled,
        grammar_spec_pack_enabled,
        batch_slab_mode,
        in_guest_mode,
        step_grammar_or_constrained,
        deepconf_active,
        force_tool_active,
        clm_residual_here,
        has_penalties_or_bias,
        persistent_or_nowait,
        think_loop_or_due);
}

inline bool parse_persistent_tool_nudges_from_json(
    const nlohmann::json& body,
    int& out_val,
    std::string& out_err)
{
    out_err.clear();
    out_val = PersistentVerifyController::kDefaultMaxToolNudges;
    if (!body.is_object()) return true;
    auto it = body.find("persistent_tool_nudges");
    if (it == body.end() || it->is_null()) return true;
    if (it->is_number_unsigned()) {
        const uint64_t u = it->get<uint64_t>();
        out_val = static_cast<int>(std::min<uint64_t>(
            u, static_cast<uint64_t>(PersistentVerifyController::kMaxToolNudgesCap)));
        return true;
    }
    if (it->is_number_integer()) {
        const int64_t v = it->get<int64_t>();
        out_val = static_cast<int>(std::clamp<int64_t>(
            v, 0, PersistentVerifyController::kMaxToolNudgesCap));
        return true;
    }
    if (it->is_number_float()) {
        const double d = it->get<double>();
        if (!std::isfinite(d) || std::trunc(d) != d) {
            out_err = "persistent_tool_nudges must be an integer (or null) in [0, 32]";
            return false;
        }
        if (d <= 0.0) {
            out_val = 0;
        } else if (d >= static_cast<double>(PersistentVerifyController::kMaxToolNudgesCap)) {
            out_val = PersistentVerifyController::kMaxToolNudgesCap;
        } else {
            out_val = static_cast<int>(d);
        }
        return true;
    }
    out_err = "persistent_tool_nudges must be an integer (or null) in [0, 32]";
    return false;
}

// W5-PersistV3: header-only think-exit tracker (zero heap allocs per token).
// Tracks rolling 32-token sampling entropy, draft accept rate, think token count and
// paragraph-boundary (\n\n inside [THINK]) detection. At each paragraph boundary it
// updates a bounded think_exit_score in [0,1]. should_force_think_close() is true ONLY
// when persist_v3_enabled && exit_lambda > 0 && persist_round == 0 && !difficulty_locked
// && think_tokens >= 32 && at a paragraph boundary && score >= lambda && !triggered_once.
// With exit_lambda <= 0 (default shadow mode) it NEVER triggers — zero behavior change.
struct PersistV3ThinkExitTracker {
    static constexpr int kEntropyWindow = 32;
    static constexpr int kMinThinkTokens = 32;
    // Paket #6 Lean-4 safety floor: suppress early-exit when p(</think>) < 0.04.
    static constexpr float kMinPCloseFloor = 0.04f;

    bool persist_v3_enabled = false;
    float exit_lambda = 0.0f;
    int persist_round = 0;
    bool difficulty_locked = false;
    // Paket #6 Lean-4 safety veto: NEVER fire early-exit while loop guard /
    // MtpAnomalyState::LoopSuspected is active (avoids 47-56% copy-loop false exit).
    bool loop_veto_active = false;

    // Rolling 32-token sampling entropy (natural-log, normalized to [0,1] via / log(32)).
    std::array<float, kEntropyWindow> entropy_ring{};
    int entropy_head = 0;
    int entropy_count = 0;
    float think_entropy_32 = 0.0f;
    bool has_entropy = false;

    // Rolling draft accept rate in [0,1] (exponential moving average, alpha = 1/32).
    float draft_accept_rate = 0.0f;
    int draft_observations = 0;
    bool has_draft_accept = false;

    int think_tokens = 0;
    bool in_think = false;
    bool prev_was_newline = false;
    bool at_paragraph_boundary = false;

    float think_exit_score = 0.0f;
    float p_think_close = 0.0f;
    bool has_p_think_close = false;
    bool triggered_once = false;

    void configure(bool enabled, float lambda, int round, bool locked) noexcept {
        persist_v3_enabled = enabled;
        exit_lambda = lambda;
        persist_round = round;
        difficulty_locked = locked;
    }

    void reset() noexcept {
        loop_veto_active = false;
        entropy_ring.fill(0.0f);
        entropy_head = 0;
        entropy_count = 0;
        think_entropy_32 = 0.0f;
        has_entropy = false;
        draft_accept_rate = 0.0f;
        draft_observations = 0;
        has_draft_accept = false;
        think_tokens = 0;
        in_think = false;
        prev_was_newline = false;
        at_paragraph_boundary = false;
        think_exit_score = 0.0f;
        p_think_close = 0.0f;
        has_p_think_close = false;
        triggered_once = false;
    }

    bool has_required_features() const noexcept {
        return has_entropy && has_p_think_close;
    }

    bool is_shadow_only() const noexcept {
        return !persist_v3_enabled || exit_lambda <= 0.0f || !has_required_features();
    }

    // True only when V3 is actively armed AND all required features have valid observations.
    // Verify cues MUST NOT be suppressed while V3 is disabled or missing features.
    bool active_exit_ready() const noexcept {
        return persist_v3_enabled &&
               exit_lambda > 0.0f &&
               has_required_features() &&
               persist_round == 0 &&
               !difficulty_locked;
    }

    // Feed one sampled token's finite Shannon entropy (nats). Never treat uninitialized 0.0 as valid.
    void observe_entropy(float entropy_nats) noexcept {
        if (!std::isfinite(entropy_nats) || entropy_nats < 0.0f) return;
        entropy_ring[static_cast<size_t>(entropy_head)] = entropy_nats;
        entropy_head = (entropy_head + 1) % kEntropyWindow;
        if (entropy_count < kEntropyWindow) ++entropy_count;
        if (entropy_count > 0) {
            float sum = 0.0f;
            for (int i = 0; i < entropy_count; ++i) sum += entropy_ring[static_cast<size_t>(i)];
            const float mean = sum / static_cast<float>(entropy_count);
            // Normalize: log(kEntropyWindow) is the max entropy for a 32-way uniform.
            const float norm = mean / 3.4657359027997265f; // ln(32)
            think_entropy_32 = norm < 0.0f ? 0.0f : (norm > 1.0f ? 1.0f : norm);
            has_entropy = true;
        }
    }

    void observe_draft_accept(bool accepted) noexcept {
        ++draft_observations;
        has_draft_accept = true;
        const float alpha = 1.0f / 32.0f;
        const float target = accepted ? 1.0f : 0.0f;
        draft_accept_rate += alpha * (target - draft_accept_rate);
        if (draft_accept_rate < 0.0f) draft_accept_rate = 0.0f;
        if (draft_accept_rate > 1.0f) draft_accept_rate = 1.0f;
    }

    void set_p_think_close(float p) noexcept {
        if (!std::isfinite(p) || p < 0.0f || p > 1.0f) return;
        p_think_close = p;
        has_p_think_close = true;
    }

    void set_loop_veto(bool veto) noexcept {
        loop_veto_active = veto;
    }

    // Feed one decoded text piece while inside [THINK]; detects \n\n paragraph boundaries
    // and clears the boundary latch as soon as new non-blank text arrives.
    void observe_think_piece(std::string_view piece) noexcept {
        if (!in_think) return;
        for (char c : piece) {
            if (c == '\n') {
                if (prev_was_newline) {
                    at_paragraph_boundary = true;
                    update_exit_score();
                }
                prev_was_newline = true;
            } else {
                prev_was_newline = false;
                if (!std::isspace(static_cast<unsigned char>(c))) {
                    at_paragraph_boundary = false;
                }
            }
        }
    }

    void observe_think_token() noexcept { ++think_tokens; }

    void set_in_think(bool v) noexcept {
        in_think = v;
        if (!v) { prev_was_newline = false; at_paragraph_boundary = false; }
    }

    void update_exit_score() noexcept {
        if (!has_required_features()) {
            think_exit_score = 0.0f;
            return;
        }
        float sum = think_entropy_32 * 0.25f + p_think_close * 0.5f;
        float weight = 0.75f;
        if (has_draft_accept) {
            sum += (1.0f - draft_accept_rate) * 0.25f;
            weight += 0.25f;
        }
        const float score = sum / weight;
        think_exit_score = score < 0.0f ? 0.0f : (score > 1.0f ? 1.0f : score);
    }

    bool should_force_think_close() const noexcept {
        if (!persist_v3_enabled) return false;
        if (exit_lambda <= 0.0f) return false; // shadow mode: NEVER triggers
        if (!has_required_features()) return false; // missing entropy or p_think_close -> shadow-only
        if (persist_round != 0) return false;
        if (difficulty_locked) return false;
        if (loop_veto_active) return false; // Paket #6 hard loop-guard veto
        if (p_think_close < kMinPCloseFloor) return false; // Paket #6 p_close floor (has_p_think_close is true)
        if (think_tokens < kMinThinkTokens) return false;
        if (!at_paragraph_boundary) return false;
        if (think_exit_score < exit_lambda) return false;
        if (triggered_once) return false;
        return true;
    }

    void mark_triggered() noexcept { triggered_once = true; at_paragraph_boundary = false; }
};

inline constexpr int kMaxTopLogprobs = 20;

// OpenAI-compatible logprobs request options (/v1/chat/completions).
struct OpenAILogprobsOptions {
    bool enabled = false;
    int top_logprobs = 0; // clamped [0, 20]
};

inline OpenAILogprobsOptions parse_openai_logprobs_options(const nlohmann::json& body) noexcept {
    OpenAILogprobsOptions opts;
    if (!body.is_object()) return opts;
    auto it_lp = body.find("logprobs");
    if (it_lp != body.end() && it_lp->is_boolean()) {
        opts.enabled = it_lp->get<bool>();
    }
    auto it_top = body.find("top_logprobs");
    if (it_top != body.end() && it_top->is_number_integer()) {
        opts.top_logprobs = std::clamp(it_top->get<int>(), 0, kMaxTopLogprobs);
    }
    return opts;
}

// W29-4: DeepConf-CB4 + Self-Certainty per-request opt-in fields
// (/v1/chat/completions). Env default is OFF (NEFON_DEEPCONF_ENABLE=0).
inline constexpr int kDeepConfServerWindowMin = 1;
inline constexpr int kDeepConfServerWindowMax = 256;
inline constexpr int kDeepConfServerMinTokensMax = 4096;

struct OpenAIDeepConfOptions {
    bool deepconf = false;
    double tau = 0.0;
    int window = 128;
    int min_tokens = 64;
    bool prune = false;
};

inline OpenAIDeepConfOptions parse_openai_deepconf_options(const nlohmann::json& body) noexcept {
    OpenAIDeepConfOptions opts;
    if (!body.is_object()) return opts;
    bool explicit_false = false;
    auto it_dc = body.find("deepconf");
    if (it_dc != body.end()) {
        if (it_dc->is_boolean()) {
            opts.deepconf = it_dc->get<bool>();
            explicit_false = !opts.deepconf;
        } else if (it_dc->is_number_integer()) {
            opts.deepconf = it_dc->get<int64_t>() != 0;
            explicit_false = !opts.deepconf;
        }
    }
    auto it_tau = body.find("deepconf_tau");
    if (it_tau != body.end() && it_tau->is_number()) {
        const double t = it_tau->get<double>();
        if (std::isfinite(t) && t > 0.0) {
            opts.tau = t;
            if (!explicit_false) opts.deepconf = true;
        }
    }
    auto it_w = body.find("deepconf_window");
    if (it_w != body.end() && it_w->is_number_integer()) {
        opts.window = std::clamp(it_w->get<int>(), kDeepConfServerWindowMin, kDeepConfServerWindowMax);
        if (!explicit_false) opts.deepconf = true;
    }
    auto it_m = body.find("deepconf_min_tokens");
    if (it_m != body.end() && it_m->is_number_integer()) {
        opts.min_tokens = std::clamp(it_m->get<int>(), 0, kDeepConfServerMinTokensMax);
        if (!explicit_false) opts.deepconf = true;
    }
    auto it_p = body.find("deepconf_prune");
    if (it_p != body.end() && it_p->is_boolean()) {
        opts.prune = it_p->get<bool>();
        if (opts.prune && !explicit_false) opts.deepconf = true;
    }
    return opts;
}

// W19-R4 (2b): OpenAI `n` validation. `n` absent/null/1 is accepted; `n > 1` is rejected with an
// actionable 400 instead of being silently ignored (`n < 1` is rejected like OpenAI does).
inline bool validate_openai_n_param(const nlohmann::json& body, std::string& out_error) {
    out_error.clear();
    if (!body.is_object()) return true;
    const auto it = body.find("n");
    if (it == body.end() || it->is_null()) return true;
    if (it->is_boolean() || !it->is_number()) {
        out_error = "Invalid 'n': expected an integer >= 1";
        return false;
    }
    const double n = it->get<double>();
    if (!std::isfinite(n) || std::floor(n) != n) {
        out_error = "Invalid 'n': expected an integer >= 1";
        return false;
    }
    if (n > 1.0) {
        out_error = "n > 1 is not supported; send parallel requests to use continuous batching";
        return false;
    }
    if (n < 1.0) {
        out_error = "Invalid 'n': expected an integer >= 1";
        return false;
    }
    return true;
}

struct TopLogprobItem {
    std::string token;
    int64_t token_id = -1;
    double logprob = 0.0;
    std::vector<uint8_t> bytes;
};

struct TokenLogprobEntry {
    int64_t token_id = -1;
    std::string token;
    double logprob = 0.0;
    std::vector<uint8_t> bytes;
    std::vector<TopLogprobItem> top_logprobs;
};

inline std::vector<uint8_t> token_utf8_bytes(const std::string& s) {
    std::vector<uint8_t> out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<uint8_t>(c));
    }
    return out;
}

// Computes log-softmax log p(tok) = logit[tok] - logsumexp(logits) and optional
// top-K alternatives (sorted descending by logprob, capped at 20).
// Fuses max + top-K selection into Pass 1 and skips expf() for tail logits
// with (logit - max) < -24.0f (max possible tail mass < 5.6e-6 even at V=147K)
// while accumulating surviving terms in double for high numerical accuracy.
template <typename DecodeFn>
inline TokenLogprobEntry compute_token_logprob_host(
    const float* logits,
    int vocab_size,
    int64_t chosen_tok,
    int top_k,
    DecodeFn&& decode_token)
{
    TokenLogprobEntry entry;
    entry.token_id = chosen_tok;
    if (!logits || vocab_size <= 0) return entry;
    const int k = std::clamp(top_k, 0, std::min(kMaxTopLogprobs, vocab_size));

    // Pass 1: fused finite max + optional top-K (K <= 20) stack array.
    std::array<std::pair<float, int32_t>, kMaxTopLogprobs> best{};
    int n_best = 0;
    float max_f = -std::numeric_limits<float>::infinity();
    if (k > 0) {
        float thresh = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if ((n_best < k || v > thresh) && std::isfinite(v)) {
                int pos = (n_best < k) ? n_best++ : (k - 1);
                while (pos > 0 && v > best[static_cast<size_t>(pos - 1)].first) {
                    best[static_cast<size_t>(pos)] = best[static_cast<size_t>(pos - 1)];
                    --pos;
                }
                best[static_cast<size_t>(pos)] = {v, i};
                if (n_best == k) {
                    thresh = best[static_cast<size_t>(k - 1)].first;
                }
            }
        }
        if (n_best > 0) {
            max_f = best[0].first;
        }
    } else {
        for (int i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (v > max_f && std::isfinite(v)) {
                max_f = v;
            }
        }
    }

    const bool has_finite = std::isfinite(max_f);
    const double max_l = has_finite ? static_cast<double>(max_f) : 0.0;

    // Pass 2: FP32 threshold skip + expf() accumulated in double.
    // Checking (-kTailCutoff <= d <= 0.0f) rejects NaN, -inf, +inf, and tail terms.
    // Worst-case omitted mass at V=147,456 with kTailCutoff=24.0f is < 5.6e-6.
    constexpr float kTailCutoff = 24.0f;
    double sum_exp = 0.0;
    if (has_finite) {
        for (int i = 0; i < vocab_size; ++i) {
            const float d = logits[i] - max_f;
            if (d >= -kTailCutoff && d <= 0.0f) {
                sum_exp += static_cast<double>(std::exp(d));
            }
        }
    }
    const double lse = (sum_exp > 0.0) ? (max_l + std::log(sum_exp)) : max_l;

    if (chosen_tok >= 0 && chosen_tok < vocab_size) {
        const double cv = static_cast<double>(logits[chosen_tok]);
        double lp = std::isfinite(cv) ? (cv - lse) : -std::numeric_limits<double>::infinity();
        if (std::isfinite(lp) && lp > 0.0) lp = 0.0;
        entry.logprob = lp;
        entry.token = decode_token(chosen_tok);
        entry.bytes = token_utf8_bytes(entry.token);
    }

    if (n_best > 0) {
        entry.top_logprobs.reserve(static_cast<size_t>(n_best));
        for (int j = 0; j < n_best; ++j) {
            TopLogprobItem item;
            const int32_t tid = best[static_cast<size_t>(j)].second;
            double lp = static_cast<double>(best[static_cast<size_t>(j)].first) - lse;
            if (std::isfinite(lp) && lp > 0.0) lp = 0.0;
            item.logprob = lp;
            item.token_id = tid;
            item.token = decode_token(static_cast<int64_t>(tid));
            item.bytes = token_utf8_bytes(item.token);
            entry.top_logprobs.push_back(std::move(item));
        }
    }
    return entry;
}

// Converts a GPU-extracted 176 B TopKLogprobRowOut into TokenLogprobEntry
// without copying full FP32 logits from device to host.
template <typename DecodeFn>
inline TokenLogprobEntry topk_logprob_row_to_entry(
    const TopKLogprobRowOut& row,
    int vocab_size,
    int64_t chosen_tok,
    int top_k,
    DecodeFn&& decode_token)
{
    TokenLogprobEntry entry;
    entry.token_id = chosen_tok;
    if (vocab_size <= 0) return entry;
    const int k = std::clamp(top_k, 0, std::min(kMaxTopLogprobs, vocab_size));

    if (chosen_tok >= 0 && chosen_tok < vocab_size) {
        double lp = -std::numeric_limits<double>::infinity();
        if (row.target_id == static_cast<int32_t>(chosen_tok)) {
            lp = static_cast<double>(row.target_logprob);
        } else {
            for (int j = 0; j < kMaxTopLogprobs; ++j) {
                if (row.top_ids[j] == static_cast<int32_t>(chosen_tok)) {
                    lp = static_cast<double>(row.top_logprobs[j]);
                    break;
                }
            }
        }
        if (std::isfinite(lp) && lp > 0.0) lp = 0.0;
        entry.logprob = lp;
        entry.token = decode_token(chosen_tok);
        entry.bytes = token_utf8_bytes(entry.token);
    }

    if (k > 0) {
        entry.top_logprobs.reserve(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) {
            const int32_t tid = row.top_ids[j];
            if (tid < 0 || tid >= vocab_size) continue;
            TopLogprobItem item;
            double lp = static_cast<double>(row.top_logprobs[j]);
            if (std::isfinite(lp) && lp > 0.0) lp = 0.0;
            item.logprob = lp;
            item.token_id = tid;
            item.token = decode_token(static_cast<int64_t>(tid));
            item.bytes = token_utf8_bytes(item.token);
            entry.top_logprobs.push_back(std::move(item));
        }
    }
    return entry;
}

inline nlohmann::json token_logprob_entry_to_json(const TokenLogprobEntry& e) {
    nlohmann::json bytes_arr = nlohmann::json::array();
    for (uint8_t b : e.bytes) bytes_arr.push_back(static_cast<int>(b));

    nlohmann::json top_arr = nlohmann::json::array();
    for (const auto& t : e.top_logprobs) {
        nlohmann::json tb = nlohmann::json::array();
        for (uint8_t b : t.bytes) tb.push_back(static_cast<int>(b));
        top_arr.push_back({
            {"token", t.token},
            {"token_id", t.token_id},
            {"logprob", t.logprob},
            {"bytes", std::move(tb)}
        });
    }
    return {
        {"token", e.token},
        {"token_id", e.token_id},
        {"logprob", e.logprob},
        {"bytes", std::move(bytes_arr)},
        {"top_logprobs", std::move(top_arr)}
    };
}

inline nlohmann::json build_openai_logprobs_json(
    bool enabled,
    const std::vector<TokenLogprobEntry>& entries)
{
    if (!enabled) {
        return nullptr;
    }
    nlohmann::json content = nlohmann::json::array();
    for (const auto& e : entries) {
        content.push_back(token_logprob_entry_to_json(e));
    }
    return {{"content", std::move(content)}};
}

// ============================================================================
// Paket #9 G6-C: Deadline-Aware Dynamic Prefill Chunk C_pf*(B) QoS Helper
// ============================================================================
// Pure header-only, constexpr, zero-allocation chunk budget keeping mixed
// decode+prefill step time under the 15.0 ms interactive deadline:
//   B=0 -> max_chunk (1024), B=1 -> 99, B=2 -> 91, B=4 -> 75, B=6 -> 58, B=8 -> 42
// Linearly interpolated between knot points and clamped to [32, max_chunk]
// (or [1, max_chunk] if a caller passes max_chunk < 32).
constexpr int compute_deadline_prefill_chunk(
    int active_decode_b,
    int max_chunk = 1024) noexcept
{
    const int hi = (max_chunk > 0) ? max_chunk : 1;
    const int lo = (hi < 32) ? hi : 32;
    if (active_decode_b <= 0) {
        return hi;
    }
    struct Knot {
        int b;
        int chunk;
    };
    constexpr std::array<Knot, 5> kKnots{{
        {1, 99},
        {2, 91},
        {4, 75},
        {6, 58},
        {8, 42},
    }};
    int raw = kKnots.back().chunk;
    if (active_decode_b <= kKnots.front().b) {
        raw = kKnots.front().chunk;
    } else if (active_decode_b >= kKnots.back().b) {
        const int extra = active_decode_b - kKnots.back().b;
        raw = (extra >= 16) ? lo : (kKnots.back().chunk - 8 * extra);
    } else {
        for (size_t i = 0; i + 1 < kKnots.size(); ++i) {
            const Knot a = kKnots[i];
            const Knot b = kKnots[i + 1];
            if (active_decode_b >= a.b && active_decode_b <= b.b) {
                const int span = b.b - a.b;
                const int num = a.chunk * (b.b - active_decode_b) +
                                b.chunk * (active_decode_b - a.b);
                // Round to nearest integer without floating point.
                raw = (num + span / 2) / span;
                break;
            }
        }
    }
    if (raw < lo) return lo;
    if (raw > hi) return hi;
    return raw;
}

// ============================================================================
// Paket #9 G3-B: Zero-Allocation FSM Forced-Span Fast-Forward Planner (KL = 0)
// ============================================================================
// Collects a contiguous run of strictly deterministic forced tokens (e.g. from
// ConstrainedGrammar::try_get_forced_token returning 1) into a caller-owned
// buffer with zero heap allocations. Never touches ambiguous (0) or dead (-1)
// transitions, preserving exact KL = 0 fidelity.
struct FsmForcedSpanPlan {
    static constexpr int kDefaultMaxSpan = 16;
    int length = 0;
    bool hit_cap = false;
    bool hit_dead_end = false;
    bool kl_zero = true;
};

template <typename QueryForcedFn, typename AdvanceFn>
inline FsmForcedSpanPlan plan_fsm_forced_span(
    int32_t* out_tokens,
    int max_span,
    QueryForcedFn&& query_forced,
    AdvanceFn&& advance,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    int32_t eos_tok = -1)
{
    FsmForcedSpanPlan plan{};
    if (!out_tokens || max_span <= 0) {
        return plan;
    }
    constexpr int64_t kMaxTokId = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    for (int i = 0; i < max_span; ++i) {
        int64_t forced = -1;
        const int32_t rc = static_cast<int32_t>(query_forced(forced));
        if (rc < 0) {
            plan.hit_dead_end = true;
            break;
        }
        if (rc == 0) {
            break;
        }
        if (forced < 0 || forced > kMaxTokId) {
            break;
        }
        const int32_t tok = static_cast<int32_t>(forced);
        if ((eos_tok >= 0 && tok == eos_tok) ||
            (banned_tok >= 0 && tok == banned_tok) ||
            (banned_tok2 >= 0 && tok == banned_tok2)) {
            break;
        }
        out_tokens[plan.length++] = tok;
        if (!advance(forced)) {
            break;
        }
    }
    if (plan.length == max_span) {
        int64_t next_forced = -1;
        if (static_cast<int32_t>(query_forced(next_forced)) > 0) {
            plan.hit_cap = true;
        }
    }
    return plan;
}

struct NemoChonkGenParams {
    int max_tokens = 4096;
    float temperature = 0.0f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int top_k = 0; // <= 0 disables top_k truncation (OpenAI behavior)
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int think_budget = -1;
    int client_think_budget = 0;
    std::string reasoning_effort;
    // Wave-81 Astra §5.1: immutable layout-effective effort from resolve_effort_for_request
    // (empty falls back to reasoning_effort for existing callers/tests).
    std::string effective_reasoning_effort;
    // Wave-81 Astra §8.3: optional X-MegaSlot-Session client-bound fairness ID (never cache proof).
    std::string session_id;
    bool start_in_think = false;
    bool allow_parallel_tools = true;
    std::vector<std::string> stop_sequences;
    std::unordered_map<int32_t, float> logit_bias;
    std::vector<int64_t> forced_after_think;
    RequestPriority priority = RequestPriority::Normal;
    std::vector<int> cache_breakpoints;
    // Wave-56 Phase-A: media-aware prefix identity. has_media=false (default) keeps every text path
    // byte-identical; the Hash128 is the request's media identity (omni::omni_request_media_identity).
    bool has_media = false;
    Hash128 media_identity{};
    // Wave-80: Optional validated multimodal override table (null for pure text -> zero overhead).
    std::shared_ptr<const omni::EmbedOverrideTable> mm_overrides;
    ResponseFormatSpec response_format;
    float nowait_bias = 0.0f;
    float think_close_ramp = 0.0f;
    float mtp_think_exit_prob = 0.0f;
    float entropy_think_exit = 0.0f;
    int think_exit_min_tokens = 32;
    int entropy_think_exit_steps = 8;
    std::string lora_adapter;
    int lora_phase_override = -1; // -1 = adapter default, 0=all, 1=think, 2=answer
    bool persistent_mode = false;
    int persistent_verify_passes = -1; // -1 = autonomous continuous mode when persistent_mode=true; >=0 = fixed passes
    int persistent_max_checks = 8;     // max checks in autonomous continuous mode (1..32)
    int persistent_tool_nudges = PersistentVerifyController::kDefaultMaxToolNudges; // max nudges when tools schema is active (0..32)
    int persistent_min_headroom = 256;
    double persistent_timeout_s = 0.0;        // 0 = no wall-clock deadline (max 86400s)
    double persistent_clock_interval_s = 0.0; // 0 = off or auto (>=60s timeout)
    std::string persistent_verify_cue;
    // P1 (Opus Packet #8): set from the request in configure_persistent_params — the latest
    // tool message carries Studio's "[STUDIO NOTICE: Tool budget" exhaustion notice, or the
    // client sent tool_choice=="none". Both force the no-tool persistent cue in run_generation.
    bool persistent_tools_budget_exhausted = false;
    bool persistent_tool_choice_none = false;
    // W5-PersistV3: cue-free persistent mode + think-exit telemetry.
    bool persist_v3 = false;               // NEFON_PERSIST_V3 or per-request persist_v3
    float persist_exit_lambda = 0.0f;      // NEFON_PERSIST_EXIT_LAMBDA [0,1]; 0 = shadow only
    int persist_round = 0;                 // per-request persist_round (0 = first round)
    bool persist_difficulty_locked = false; // per-request persist_difficulty_locked
    int persist_tool_nudges_override = -1; // -1 = unset; [0,32] = explicit persistent_tool_nudges
    std::string prefill_forced_prefix; // PR 2: forced prefix prepended at effort=none (seeds ToolCallFloodGuard)
    std::string last_user_text;        // PR 3: last user message text (copy-intent check for prompt-echo guard)
    // CH-DSG opt-in tool-output corpus harvested from incoming `tool` messages (empty when NEFON_CH_DSG_ENABLE=0).
    std::vector<std::string> ch_dsg_tool_outputs;
    std::vector<std::string> ch_dsg_tool_names;
    // Wave-100 (Invention BC/BD): optional per-request tool-span tombstones (`tombstone_spans: [[s, e], ...]`).
    // Strictly ignored / empty when NEFON_DSA_TOOL_TOMBSTONE=0 (default).
    std::vector<hf::nemochonk::tool_tombstone::ToolTombstoneSpan> tombstone_spans;
    uint8_t clm_scope_id = 0;                 // optional per-request .clm namespace (0..255)
    bool return_logprobs = false;             // W8-11: OpenAI logprobs: true (0 overhead when false)
    int top_logprobs = 0;                     // W8-11: OpenAI top_logprobs clamped [0, 20]
    // W29-4: DeepConf-CB4 + Self-Certainty opt-in telemetry / pruning.
    bool deepconf = false;
    double deepconf_tau = 0.0;
    int deepconf_window = 128;
    int deepconf_min_tokens = 64;
    bool deepconf_prune = false;
};

// [THINK] opener to hard-ban for this request, or -1. Keyed on the REQUESTED effort, so a
// "none" served under a cached higher-effort header (cap/hybrid/append) is guarded as well.
// Purely a sampler mask: prompt tokens and prefix cache are untouched.
inline int32_t resolve_think_open_ban(
    const std::string& requested_effort, int64_t think_open_id, int vocab_size) noexcept
{
    return (requested_effort == "none" && think_open_id >= 0 && think_open_id < vocab_size)
        ? static_cast<int32_t>(think_open_id)
        : -1;
}

// Builds the per-request GPU-sampler bias list. Client biases on a banned token are dropped
// so they can never lift it back above the -1e30 ban.
inline void build_base_logit_bias(
    const std::unordered_map<int32_t, float>& client_bias,
    int vocab_size,
    int32_t banned_tok,
    int32_t banned_tok2,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_vals)
{
    out_ids.clear();
    out_vals.clear();
    for (const auto& [tok, bias] : client_bias) {
        if (tok >= 0 && tok < vocab_size && tok != banned_tok && tok != banned_tok2) {
            out_ids.push_back(tok);
            out_vals.push_back(bias);
        }
    }
    auto add_ban = [&](int32_t tok) {
        if (tok >= 0 && tok < vocab_size) {
            out_ids.push_back(tok);
            out_vals.push_back(-1e30f);
        }
    };
    add_ban(banned_tok);
    if (banned_tok2 != banned_tok) add_ban(banned_tok2);
}

// CPU sampler behind NemoChonkHttpServer::sample_logits (engine-free, unit-testable).
int32_t sample_logits_host(
    const float* logits,
    int vocab_size,
    const NemoChonkGenParams& params,
    const std::vector<int64_t>& gen_ids,
    uint64_t& rng_state,
    int32_t banned_tok,
    int32_t banned_tok2,
    const uint32_t* grammar_mask,
    bool mask_reserved_992_995,
    int32_t eos_id);

struct NemoChonkGenResult {
    std::vector<int64_t> gen_ids;
    std::string finish_reason = "length";
    std::string matched_stop_sequence;
    size_t prefix_hit = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t spec_steps = 0;
    uint64_t spec_verified = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_consumed = 0;
    double mean_draft_k = 0.0;
    uint64_t injected_tokens = 0;
    uint64_t m1_steps = 0;
    int reasoning_tokens = 0;
    int persistent_verify_passes_used = 0;
    std::string persistent_stop_reason;
    // PR 2 + PR 3: generic loop / tool-flood guard telemetry (all effort tiers).
    std::string loop_stop_reason;
    bool tool_flood_stopped = false;
    bool recovered_loop = false;
    bool prompt_echo_warn = false;
    uint64_t persistent_cues_requested = 0;
    uint64_t persistent_cues_started = 0;
    uint64_t persistent_cues_completed = 0;
    uint64_t persistent_cues_interrupted = 0;
    uint64_t persistent_tool_peek_bypasses = 0;
    // W5-PersistV3 think-exit telemetry.
    float think_exit_score = 0.0f;
    bool think_exit_triggered = false;
    float think_entropy_32 = 0.0f;
    float draft_accept_rate = 0.0f;
    int think_tokens = 0;
    // W7B: shadow-only ThinkBrake (</think> logit-margin) & MTP anomaly state.
    float think_brake_margin = -1.0f;
    float think_brake_ema_margin = -1.0f;
    bool think_brake_ready = false;
    int mtp_anomaly_state = 0; // 0=Normal, 1=LoopSuspected, 2=HighDifficulty
    // B2 (Opus Window #1): separate telemetry flag for the client tool-budget notice
    // (Studio budget notice / tool_choice=="none"). persistent_stop_reason itself is
    // never suffixed — Studio compares it exactly (e.g. == "deadline_exceeded").
    bool persistent_budget_notice = false;
    double persistent_elapsed_s = 0.0;
    double persistent_timeout_s = 0.0;
    bool aborted = false;
    bool preempted = false;
    bool chunk_preempted = false;
    bool console_aborted = false;
    bool think_forced = false;
    double clm_hit_pct = 0.0;
    size_t mtp_accepted_tokens = 0;
    size_t clm_accepted_tokens = 0;
    size_t actual_reused_tokens = 0;
    // W7-15: Opt-in InfGram 4 KiB shadow/proposal telemetry (zero when disabled).
    uint64_t infgram_queries = 0;
    uint64_t infgram_hits = 0;
    uint64_t infgram_ood_skips = 0;
    double infgram_hit_rate = 0.0;
    // W8-11: OpenAI-compatible token logprobs (empty / zero allocations when disabled).
    std::vector<TokenLogprobEntry> logprobs;
    // W29-4: DeepConf-CB4 + Self-Certainty read-only telemetry (inactive by default).
    bool deepconf_active = false;
    bool deepconf_pruned = false;
    double deepconf_group_conf = std::numeric_limits<double>::quiet_NaN();
    double deepconf_lowest_group_conf = std::numeric_limits<double>::quiet_NaN();
    double deepconf_tail_conf = std::numeric_limits<double>::quiet_NaN();
    double deepconf_self_certainty = std::numeric_limits<double>::quiet_NaN();
    double deepconf_mean_entropy = std::numeric_limits<double>::quiet_NaN();
    // W19-R4: scheduler observability + W19-B3 coalesced-batch provenance.
    double queue_ms = 0.0;                    // wall time waiting for the PriorityTurnGate lease
    double park_ms = 0.0;                     // wall time parked in the coalescing rendezvous
    int batch_size = 1;                       // 1 = plain B=1 generation
    uint64_t batch_steps = 0;                 // forward_batch_decode steps this row took part in
    size_t batch_shared_prefix_len = 0;       // shared prompt length P of the coalesced prefill
    // Wave-81 Astra §5.1/§8.3: per-turn prefix and non-batching telemetry.
    size_t prefix_common_tokens = 0;
    size_t prefix_probed_tokens = 0;
    size_t prefix_matched_tokens = 0;
    size_t prefix_restored_tokens = 0;
    size_t prefix_replayed_tokens = 0;
    int prefix_first_diff = -1;
    std::string prefix_miss_reason = "none";
    double checkpoint_ms = 0.0;
    std::string non_batch_reason;
    // Wave-82 Track B2: per-request continuous streaming batch telemetry.
    std::string batch_mode = "solo";          // "solo" | "hetero_b2" | "hetero_b4" | "cohort_b2" | "cohort_b4"
    double batch_size_avg = 1.0;              // mean active batch size across decode steps joined
    double batch_agg_tok_s = 0.0;             // aggregate batch decode tok/s across joined steps
    double coalesce_wait_ms = 0.0;            // total enqueue->admission wait (backward compat; includes queue wait)
    double coalesce_window_wait_ms = 0.0;     // actual coalesce window sleep (W137-E)
};

// Wave-81 Astra §5.1: one immutable effort plan shared by prompt layout, start_in_think,
// [THINK] open-ban, and V4 guard tier.
struct RequestEffortPlan {
    std::string requested_effort;
    std::string effective_effort;
    bool start_in_think = false;
};

inline RequestEffortPlan resolve_request_effort_plan(
    const std::string& requested_effort,
    const std::string& resolved_effective_effort)
{
    RequestEffortPlan p;
    p.requested_effort = requested_effort;
    p.effective_effort = resolved_effective_effort.empty() ? requested_effort : resolved_effective_effort;
    // Direct "none" always hard-bans [THINK], so keep start_in_think and V4 guard tier aligned.
    if (p.requested_effort == "none") {
        p.effective_effort = "none";
    }
    p.start_in_think = (p.effective_effort != "none");
    return p;
}

// Wave-81 Astra §5.1: derive canonical V4 tier & skip flag directly from NemoChonkGenParams
// (shared by live exact-logit reuse key and V4 guard; Max and Persistent normalize identically).
inline hf::nemochonk::v4_nested::V4EffortTier resolve_canonical_v4_key_from_params(
    const NemoChonkGenParams& params,
    bool v4_none_adaptive,
    bool v4_skip_on_effort_none,
    bool& out_skip_req) noexcept
{
    using hf::nemochonk::v4_nested::V4EffortTier;
    const std::string& eff = params.effective_reasoning_effort.empty()
        ? params.reasoning_effort
        : params.effective_reasoning_effort;
    V4EffortTier tier = V4EffortTier::Medium;
    if (params.reasoning_effort == "none" || eff == "none") {
        tier = V4EffortTier::None;
    } else if (params.persistent_mode) {
        tier = V4EffortTier::Persistent;
    } else if (!hf::nemochonk::v4_nested::parse_v4_effort_tier(eff, tier)) {
        tier = V4EffortTier::Medium;
    }
    const bool eff_none_adapt = v4_none_adaptive && !v4_skip_on_effort_none;
    out_skip_req = (v4_skip_on_effort_none &&
                    (params.reasoning_effort == "none" || eff == "none" ||
                     (tier == V4EffortTier::None && !eff_none_adapt)));
    return hf::nemochonk::v4_nested::canonical_v4_prefix_tier(tier);
}

inline bool live_exact_v4_key_matches(
    hf::nemochonk::v4_nested::V4EffortTier cached_tier,
    bool cached_skip,
    hf::nemochonk::v4_nested::V4EffortTier req_tier,
    bool req_skip) noexcept
{
    return hf::nemochonk::v4_nested::canonical_v4_prefix_tier(cached_tier) ==
               hf::nemochonk::v4_nested::canonical_v4_prefix_tier(req_tier) &&
           cached_skip == req_skip;
}

// PR 3 + Astra-H2 Fix #6: CLM sidecar learning must skip loop, recovered-loop, and tool-flood
// stops — NEVER normal finish_reason=="length".
inline bool should_skip_clm_learning_for_result(const NemoChonkGenResult& res) noexcept {
    return !res.loop_stop_reason.empty() || res.tool_flood_stopped || res.recovered_loop;
}

struct ClmCleanSegment {
    std::vector<int32_t> tokens;
    size_t first_target_idx = 0;
};

// Split gen_ids around synthetic injected ranges ([begin, end)) so 0 synthetic cue, clock-reminder,
// or force-close tokens ever enter CLM learning and no false n-gram bridges across an omitted span.
inline std::vector<ClmCleanSegment> extract_clean_clm_segments(
    const std::vector<int64_t>& prompt_ids,
    const std::vector<int64_t>& gen_ids,
    const std::vector<std::pair<size_t, size_t>>& synthetic_ranges,
    size_t prompt_ctx_cap = 12u,
    size_t min_seg_tokens = 6u)
{
    std::vector<ClmCleanSegment> out;
    if (gen_ids.empty()) return out;

    std::vector<std::pair<size_t, size_t>> merged;
    merged.reserve(synthetic_ranges.size());
    for (const auto& [b_raw, e_raw] : synthetic_ranges) {
        const size_t b = std::min(b_raw, gen_ids.size());
        const size_t e = std::min(e_raw, gen_ids.size());
        if (b < e) merged.emplace_back(b, e);
    }
    std::sort(merged.begin(), merged.end());
    std::vector<std::pair<size_t, size_t>> norm;
    for (const auto& r : merged) {
        if (!norm.empty() && r.first <= norm.back().second) {
            norm.back().second = std::max(norm.back().second, r.second);
        } else {
            norm.push_back(r);
        }
    }

    auto push_seg = [&](size_t b, size_t e, bool include_prompt_ctx) {
        if (e <= b || (e - b) < min_seg_tokens) return;
        ClmCleanSegment seg;
        const size_t p_ctx = include_prompt_ctx ? std::min(prompt_ctx_cap, prompt_ids.size()) : 0u;
        const size_t p_off = prompt_ids.size() - p_ctx;
        seg.tokens.reserve(p_ctx + (e - b));
        for (size_t i = 0; i < p_ctx; ++i) {
            seg.tokens.push_back(static_cast<int32_t>(prompt_ids[p_off + i]));
        }
        for (size_t i = b; i < e; ++i) {
            seg.tokens.push_back(static_cast<int32_t>(gen_ids[i]));
        }
        seg.first_target_idx = p_ctx;
        out.push_back(std::move(seg));
    };

    size_t cursor = 0;
    for (const auto& [b, e] : norm) {
        if (cursor < b) {
            push_seg(cursor, b, cursor == 0);
        }
        cursor = e;
    }
    if (cursor < gen_ids.size()) {
        push_seg(cursor, gen_ids.size(), cursor == 0);
    }
    return out;
}

enum class InnerBurstStopReason : uint8_t {
    None = 0,
    ThinkLoopClose,
    PersistentMidClose,
    ThinkBudgetDue,
    ForceToolDue,
    GrammarTurnedOn,
    NowaitTurnedOff,
};

// Shared per-token inner stop check for Verify and Schnellspur (K=64) commit loops so a burst
// cannot overshoot deadline, think-loop, budget, tool-force, grammar or nowait boundaries.
inline InnerBurstStopReason check_inner_burst_post_emit_stop(
    bool think_loop_force_close,
    bool in_think,
    bool persistent_enabled,
    PersistentVerifyController& persistent_ctrl,
    bool think_budget_due,
    bool force_tool_due,
    bool grammar_just_turned_on,
    bool nowait_just_turned_off,
    std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept
{
    if (think_loop_force_close && in_think) {
        return InnerBurstStopReason::ThinkLoopClose;
    }
    if (persistent_enabled && persistent_ctrl.should_force_close_mid_think(in_think, now)) {
        return InnerBurstStopReason::PersistentMidClose;
    }
    if (think_budget_due) {
        return InnerBurstStopReason::ThinkBudgetDue;
    }
    if (force_tool_due) {
        return InnerBurstStopReason::ForceToolDue;
    }
    if (grammar_just_turned_on) {
        return InnerBurstStopReason::GrammarTurnedOn;
    }
    if (nowait_just_turned_off) {
        return InnerBurstStopReason::NowaitTurnedOff;
    }
    return InnerBurstStopReason::None;
}

struct NemoChonkWarmResult {
    bool ok = false;
    bool aborted = false;
    bool cached = false;
    bool chunk_preempted = false;
    size_t prompt_tokens = 0;
    size_t prefix_hit_tokens = 0;
    size_t committed_tokens = 0;
    double prefill_ms = 0.0;
};

struct NemoChonkMetricsSnapshot {
    uint64_t requests_total = 0;
    uint64_t requests_completed_total = 0;
    uint64_t errors_total = 0;
    uint64_t requests_cancelled_total = 0;
    uint64_t requests_zero_output_total = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t prefix_hit_tokens_total = 0;
    uint64_t prefix_full_hits_total = 0;
    uint64_t prefix_cold_total = 0;
    uint64_t prefix_mismatch_early_total = 0;
    uint64_t prefix_mismatch_late_total = 0;
    uint64_t output_tokens_total = 0;
    uint64_t reasoning_tokens_total = 0;
    double prefill_seconds_total = 0.0;
    double decode_seconds_total = 0.0;
    uint64_t decode_tokens_total = 0;
    uint64_t spec_steps_total = 0;
    uint64_t spec_accepted_tokens_total = 0;
    uint64_t m1_steps_total = 0;
    uint64_t think_budget_forced_total = 0;
    uint64_t clm_draft_hits_total = 0;
    uint64_t clm_draft_accepts_total = 0;
    uint64_t clm_residual_fires_total = 0;
    uint64_t mult_kv_shadow_candidates_total = 0;   // Wave-77B: prompt rows whose >= 16-token context recurred (NEFON_MULT_KV_SHADOW=1)
    uint64_t mult_kv_shadow_tokens_total = 0;       // Wave-77B: prompt rows scanned by the mult-KV shadow telemetry
    bool busy = false;
    int seq_len = 0;
    int effective_max_context_tokens = 0;
    size_t device_memory_used_bytes = 0;
    size_t device_memory_total_bytes = 0;
    NemoChonkKvMode kv_mode = NemoChonkKvMode::Auto;
    bool statetier_int8 = false;
    double vram_tail_gbps = 0.0;              // Wave-60A: WDDM VRAM tail residency bandwidth (GB/s)
    bool wddm_eviction_detected = false;      // Wave-60A: sticky WDDM eviction flag
    NemoChonkMoeStats moe{};
    NemoChonkPrefixCacheStats prefix_cache{};
};

/// Format NemoChonk Prometheus text exposition (`/metrics`).
std::string format_nemochonk_prometheus_metrics(const NemoChonkMetricsSnapshot& snap);

/// Pure prefill plan helper so prefix-cache hits never exceed current_seq_len() or
/// cause eval_prefill() to throw `start_pos > current_seq_len`.
struct NemoChonkPrefillPlan {
    size_t prefix_hit = 0;
    size_t eval_start = 0;
    bool reset_before_prefill = false;
};

inline NemoChonkPrefillPlan plan_nemochonk_prefill(
    size_t prompt_len,
    size_t raw_prefix_hit,
    int current_seq_len) noexcept
{
    NemoChonkPrefillPlan plan{};
    if (prompt_len == 0) {
        return plan;
    }
    plan.prefix_hit = (raw_prefix_hit >= prompt_len) ? (prompt_len - 1) : raw_prefix_hit;
    const size_t cur_len = (current_seq_len > 0) ? static_cast<size_t>(current_seq_len) : 0;
    // Always pass full prompt at eval_start=0 so NemoChonkEngine::eval_prefill either reuses
    // matching live history or restores the cached prefix snapshot via restore_longest_prefix().
    // When cached prefix_hit exceeds live current_seq_len(), reset first so eval_prefill
    // restores the longer cached snapshot instead of only keeping the shorter live prefix.
    plan.eval_start = 0;
    plan.reset_before_prefill = (plan.prefix_hit > cur_len);
    return plan;
}

/// Wave-120 B: executes the HTTP `reset_before_prefill` pre-reset UNLESS the engine defers it into
/// eval_prefill_impl (NEFON_PRO7_PREFIX_SKIP_REUPLOAD=1 + a live W119b-A candidate + a diverging
/// live history). With the flag OFF the engine answers false on its first branch, so this is
/// exactly `eng.reset_sequence()`. Mock engines without the hook always reset eagerly.
template <typename Eng>
inline void engine_reset_before_prefill(Eng& eng, const int64_t* tokens, int n_tokens,
                                        const omni::EmbedOverrideTable* mm_overrides) {
    bool deferred = false;
    if constexpr (requires { eng.pro7_prefix_skip_defers_http_reset(tokens, n_tokens, mm_overrides); }) {
        deferred = eng.pro7_prefix_skip_defers_http_reset(tokens, n_tokens, mm_overrides);
    }
    if (!deferred) eng.reset_sequence();
}

/// Serialize JSON safely, replacing truncated or invalid UTF-8 sequences with U+FFFD
/// instead of throwing nlohmann::json::type_error.
inline bool resolve_requested_lora_phase(
    const nlohmann::json& body,
    int& out_phase_override,
    std::string& out_err)
{
    out_phase_override = -1;
    out_err.clear();
    if (!body.is_object() || !body.contains("lora_phase")) {
        return true;
    }
    const auto& v = body["lora_phase"];
    if (v.is_null()) {
        return true;
    }
    if (!v.is_string()) {
        out_err = "\"lora_phase\" must be a string (\"all\", \"think\", \"answer\") or null";
        return false;
    }
    const std::string raw = v.get<std::string>();
    if (raw.empty()) {
        return true;
    }
    uint8_t gate = 0u;
    if (!try_parse_lora_phase_gate(raw, gate)) {
        out_err = "Invalid \"lora_phase\" '" + raw + "' (expected \"all\", \"think\", or \"answer\")";
        return false;
    }
    out_phase_override = static_cast<int>(gate);
    return true;
}

inline std::vector<std::pair<std::string, std::string>> extract_role_text_pairs(
    const nlohmann::json& messages)
{
    std::vector<std::pair<std::string, std::string>> out;
    if (!messages.is_array()) return out;
    out.reserve(messages.size());
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", "");
        const auto cit = m.find("content");
        std::string text;
        if (cit != m.end() && !cit->is_null()) {
            if (cit->is_string()) {
                text = cit->get<std::string>();
            } else if (cit->is_array()) {
                for (const auto& part : *cit) {
                    if (part.is_string()) {
                        if (!text.empty()) text.push_back('\n');
                        text += part.get<std::string>();
                    } else if (part.is_object() && part.value("type", "") == "text" &&
                               part.contains("text") && part["text"].is_string()) {
                        if (!text.empty()) text.push_back('\n');
                        text += part["text"].get<std::string>();
                    }
                }
            }
        }
        out.emplace_back(role, std::move(text));
    }
    return out;
}

inline bool is_memcards_forced_header(std::string_view raw) {
    const std::string low = auto_route::ascii_lower(auto_route::trim_ascii(raw));
    return low == "force" || low == "on" || low == "1" || low == "true" || low == "yes";
}

// Wave-109 Track D: lightweight pre-render check for reasoning_effort == "none"
// across OpenAI & Anthropic payload shapes (zero heap churn when explicit field matches).
inline bool peek_request_effort_is_none(
    const nlohmann::json& body,
    std::string_view default_effort,
    bool is_anthropic = false)
{
    auto eq_none = [](std::string_view sv) noexcept -> bool {
        const auto t = auto_route::trim_ascii(sv);
        if (t.size() != 4) return false;
        return std::tolower(static_cast<unsigned char>(t[0])) == 'n' &&
               std::tolower(static_cast<unsigned char>(t[1])) == 'o' &&
               std::tolower(static_cast<unsigned char>(t[2])) == 'n' &&
               std::tolower(static_cast<unsigned char>(t[3])) == 'e';
    };
    if (is_anthropic && body.contains("thinking") && body["thinking"].is_object()) {
        const auto& th = body["thinking"];
        if (th.contains("type") && th["type"].is_string() &&
            auto_route::ascii_lower(auto_route::trim_ascii(th["type"].get<std::string>())) == "disabled") {
            return true;
        }
    }
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean() &&
        !body["enable_thinking"].get<bool>()) {
        return true;
    }
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean() &&
            !kw["enable_thinking"].get<bool>()) {
            return true;
        }
    }
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        return eq_none(body["reasoning_effort"].get<std::string>());
    }
    if (body.contains("output_config") && body["output_config"].is_object() &&
        body["output_config"].contains("effort") && body["output_config"]["effort"].is_string()) {
        return eq_none(body["output_config"]["effort"].get<std::string>());
    }
    if (body.contains("reasoning") && body["reasoning"].is_object() &&
        body["reasoning"].contains("effort") && body["reasoning"]["effort"].is_string()) {
        return eq_none(body["reasoning"]["effort"].get<std::string>());
    }
    return eq_none(default_effort);
}

inline bool should_skip_memcards_for_effort(
    bool skip_effort_none_enabled,
    bool effort_is_none,
    std::string_view memcards_header)
{
    if (!skip_effort_none_enabled || !effort_is_none) return false;
    return !is_memcards_forced_header(memcards_header);
}

inline bool should_guard_step0_empty_eos(
    bool guard_enabled,
    int64_t next_tok,
    int64_t eos_tok_id,
    bool has_tools,
    bool has_grammar,
    int max_tokens,
    const std::vector<std::string>& stop_sequences) noexcept
{
    if (!guard_enabled || eos_tok_id < 0 || next_tok != eos_tok_id) return false;
    if (has_tools || has_grammar || max_tokens <= 0 || !stop_sequences.empty()) return false;
    return true;
}

// Wave-110B: when reasoning effort == "none", the step0-empty-eos rescue guard must also
// suppress [THINK] / [/THINK] so rescuing an empty step-0 <EOS> never opens a hidden think block.
inline bool step0_empty_eos_suppresses_think(std::string_view effective_reasoning_effort) noexcept {
    return hf::nemochonk::w110b_v4_seg::step0_empty_eos_suppresses_think(effective_reasoning_effort);
}

inline void append_step0_empty_eos_biases(
    int32_t eos_tok_id,
    std::string_view effective_reasoning_effort,
    int64_t think_open_id,
    int64_t think_close_id,
    int vocab_size,
    std::vector<int32_t>& bias_ids,
    std::vector<float>& bias_vals)
{
    hf::nemochonk::w110b_v4_seg::append_step0_empty_eos_biases(
        eos_tok_id, effective_reasoning_effort, think_open_id, think_close_id,
        vocab_size, bias_ids, bias_vals);
}

inline bool messages_contain_memcards_tag(const nlohmann::json& messages) noexcept {
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const auto cit = m.find("content");
        if (cit == m.end() || cit->is_null()) continue;
        if (cit->is_string()) {
            if (auto_route::contains_memcards_tag(cit->get_ref<const std::string&>())) return true;
        } else if (cit->is_array()) {
            for (const auto& part : *cit) {
                if (part.is_string()) {
                    if (auto_route::contains_memcards_tag(part.get_ref<const std::string&>())) return true;
                } else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                    if (auto_route::contains_memcards_tag(part["text"].get_ref<const std::string&>())) return true;
                }
            }
        }
    }
    return false;
}

inline bool prepend_memcards_to_first_substantive_user(
    nlohmann::json& messages,
    const std::string& block)
{
    if (!messages.is_array() || block.empty()) return false;
    for (auto& m : messages) {
        if (!m.is_object() || m.value("role", "") != "user") continue;
        auto cit = m.find("content");
        if (cit == m.end() || cit->is_null()) continue;
        if (cit->is_string()) {
            const std::string& cur = cit->get_ref<const std::string&>();
            if (!auto_route::is_substantive_user_text(cur)) continue;
            *cit = block + cur;
            return true;
        }
        if (cit->is_array()) {
            std::string acc;
            int first_text_idx = -1;
            for (size_t i = 0; i < cit->size(); ++i) {
                const auto& part = (*cit)[i];
                if (part.is_string()) {
                    if (first_text_idx < 0) first_text_idx = static_cast<int>(i);
                    acc += part.get_ref<const std::string&>();
                } else if (part.is_object() && part.value("type", "") == "text" &&
                           part.contains("text") && part["text"].is_string()) {
                    if (first_text_idx < 0) first_text_idx = static_cast<int>(i);
                    acc += part["text"].get_ref<const std::string&>();
                }
            }
            if (first_text_idx >= 0 && auto_route::is_substantive_user_text(acc)) {
                auto& target = (*cit)[static_cast<size_t>(first_text_idx)];
                if (target.is_string()) {
                    target = block + target.get_ref<const std::string&>();
                } else {
                    target["text"] = block + target["text"].get_ref<const std::string&>();
                }
                return true;
            }
        }
    }
    return false;
}

inline bool resolve_requested_lora_adapter(
    const nlohmann::json& body,
    const std::string& base_model_id,
    const std::vector<std::string>& loaded_names,
    std::string& out_adapter,
    std::string& out_err,
    const std::string& pinned_adapter = {},
    const char** out_origin = nullptr)
{
    out_adapter.clear();
    out_err.clear();
    if (out_origin) *out_origin = "none";

    auto is_loaded = [&](const std::string& n) -> bool {
        return std::find(loaded_names.begin(), loaded_names.end(), n) != loaded_names.end();
    };
    auto format_available = [&]() -> std::string {
        std::string s = "loaded: [";
        for (size_t i = 0; i < loaded_names.size(); ++i) {
            if (i > 0) s += ", ";
            s += loaded_names[i];
        }
        s += "]";
        return s;
    };

    // Priority 1: explicit "lora_adapter" field (null or "" explicitly forces base model!)
    if (body.is_object() && body.contains("lora_adapter")) {
        const auto& v = body["lora_adapter"];
        if (v.is_null()) {
            if (out_origin) *out_origin = "explicit_base";
            return true;
        }
        if (!v.is_string()) {
            out_err = "\"lora_adapter\" must be a string or null";
            return false;
        }
        const std::string req = v.get<std::string>();
        if (req.empty()) {
            if (out_origin) *out_origin = "explicit_base";
            return true;
        }
        if (!is_loaded(req)) {
            out_err = "Unknown lora_adapter '" + req + "' (" + format_available() + ")";
            return false;
        }
        out_adapter = req;
        if (out_origin) *out_origin = "explicit";
        return true;
    }

    // Priority 2: "model" field (<base>:<adapter>, <anything>:<adapter>, or exact <adapter>)
    if (body.is_object() && body.contains("model") && body["model"].is_string()) {
        const std::string req_model = body["model"].get<std::string>();
        if (req_model == base_model_id) {
            // Base/default model name without explicit lora_adapter inherits pinned adapter if set.
            if (!pinned_adapter.empty() && is_loaded(pinned_adapter)) {
                out_adapter = pinned_adapter;
                if (out_origin) *out_origin = "pinned";
            }
            return true;
        }
        if (!req_model.empty()) {
            if (is_loaded(req_model)) {
                out_adapter = req_model;
                if (out_origin) *out_origin = "explicit";
                return true;
            }
            const size_t colon = req_model.rfind(':');
            if (colon != std::string::npos) {
                const std::string suffix = req_model.substr(colon + 1);
                if (!suffix.empty() && is_loaded(suffix)) {
                    out_adapter = suffix;
                    if (out_origin) *out_origin = "explicit";
                    return true;
                }
                if (!loaded_names.empty()) {
                    out_err = "Unknown runtime LoRA adapter '" + suffix + "' in model '" + req_model +
                              "' (" + format_available() + ")";
                    return false;
                }
            }
        }
    }

    // Priority 3: untagged request inherits server-level pinned adapter (--lora-pinned).
    if (!pinned_adapter.empty() && is_loaded(pinned_adapter)) {
        out_adapter = pinned_adapter;
        if (out_origin) *out_origin = "pinned";
    }
    return true;
}

inline std::string safe_json_dump(const nlohmann::json& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

inline uint8_t parse_clm_scope_id(const nlohmann::json& body) noexcept {
    if (!body.is_object() || !body.contains("clm_scope_id")) return 0;
    const auto& v = body["clm_scope_id"];
    if (!v.is_number_integer()) return 0;
    return static_cast<uint8_t>(std::clamp(v.get<int64_t>(), int64_t{0}, int64_t{255}));
}

inline ClmControlDenylist build_clm_control_denylist(const TekkenTokenizer& tok) {
    ClmControlDenylist dl;
    auto add_id = [&](int64_t id) {
        if (id >= 0 && id <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            dl.add(static_cast<int32_t>(id));
        }
    };
    add_id(tok.bos_token_id());
    add_id(tok.eos_token_id());
    add_id(tok.think_open_id());
    add_id(tok.think_close_id());
    add_id(tok.inst_open_id());
    add_id(tok.inst_close_id());
    add_id(tok.tool_calls_id());
    add_id(tok.args_id());
    add_id(tok.available_tools_open_id());
    add_id(tok.available_tools_close_id());
    add_id(tok.tool_results_open_id());
    add_id(tok.tool_results_close_id());
    add_id(tok.system_prompt_open_id());
    add_id(tok.system_prompt_close_id());
    add_id(tok.model_settings_open_id());
    add_id(tok.model_settings_close_id());
    const int V = tok.vocab_size();
    for (int i = 0; i < V; ++i) {
        if (tok.is_special_token(i)) {
            dl.add(static_cast<int32_t>(i));
        }
    }
    return dl;
}

// ---------------------------------------------------------------------------
// Wave-77B Opus #19 Invention 5B, Step 1: opt-in NEFON_MULT_KV_SHADOW=1 token-repeat shadow
// telemetry. Pure CPU; zero KV mutation, zero logit change, zero GPU sync, zero work when OFF.
//
// For every prompt token i the multiplicity-KV commit rule asks whether the draft SAM's longest
// suffix match reaches match_len_min (= 16), i.e. whether the (match_len_min)-token context that
// ends at i already occurred earlier in the sequence. Each such row is one merge candidate whose
// KV could collapse into the earlier copy; prefix-hit rows are repeated *session* spans restored
// from the previous turn's cached prefix. Counts are exact: hash hits are verified token-by-token,
// so a candidate is never over-counted (a 64-bit collision could only ever under-count).
// ---------------------------------------------------------------------------

inline bool mult_kv_shadow_env_enabled(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes");
}

struct MultKvShadowReport {
    uint64_t prompt_tokens     = 0;   // tokens scanned
    uint64_t prefix_hit_tokens = 0;   // rows inside the restored session span (<= prompt_tokens)
    uint64_t repeat_candidates = 0;   // rows whose >= match_len_min context recurred earlier
    uint64_t repeat_spans      = 0;   // maximal runs of consecutive candidate rows
    double   est_kv_reduction  = 0.0; // repeat_candidates / prompt_tokens: upper bound of mergeable KV rows
};

inline MultKvShadowReport count_mult_kv_shadow_candidates(
    const int64_t* ids, size_t n, size_t prefix_hit, uint32_t match_len_min)
{
    MultKvShadowReport r;
    r.prompt_tokens     = n;
    r.prefix_hit_tokens = std::min(prefix_hit, n);
    const size_t m = match_len_min;
    if (!ids || m == 0 || n < m + 1u) return r;

    // Rolling 64-bit polynomial hash over the context window ids[c .. c + m) of token c + m.
    constexpr uint64_t kB = 0x100000001b3ull;   // FNV prime
    uint64_t pow = 1;
    for (size_t k = 1; k < m; ++k) pow *= kB;   // kB^(m-1)
    uint64_t h = 0;
    for (size_t k = 0; k < m; ++k) h = h * kB + static_cast<uint64_t>(ids[k]);
    std::unordered_map<uint64_t, uint32_t> first_ctx;   // context hash -> first start position
    first_ctx.reserve(std::min(n, size_t{1} << 20));
    bool in_span = false;
    for (size_t c = 0; c + m < n; ++c) {
        if (c > 0) {
            h = (h - static_cast<uint64_t>(ids[c - 1]) * pow) * kB + static_cast<uint64_t>(ids[c - 1 + m]);
        }
        const uint64_t key = h * 0x9e3779b97f4a7c15ull ^ (h >> 29);
        auto it = first_ctx.find(key);
        if (it != first_ctx.end() && std::equal(ids + it->second, ids + it->second + m, ids + c)) {
            ++r.repeat_candidates;
            if (!in_span) ++r.repeat_spans;
            in_span = true;
        } else {
            if (it == first_ctx.end()) first_ctx.emplace(key, static_cast<uint32_t>(c));
            in_span = false;
        }
    }
    r.est_kv_reduction = n ? static_cast<double>(r.repeat_candidates) / static_cast<double>(n) : 0.0;
    return r;
}

// Per-server counters. The caller gates on enabled(): when OFF nothing is touched (no allocation,
// no atomics), so the default build has zero overhead. Thread-safe (atomics only).
class MultKvShadowTelemetry {
public:
    explicit MultKvShadowTelemetry(bool enabled, mult_kv::MultiplicityShadowConfig cfg = {})
        noexcept : enabled_(enabled), cfg_(cfg) {}

    bool     enabled() const noexcept { return enabled_; }
    uint32_t match_len_min() const noexcept { return cfg_.match_len_min; }
    uint64_t candidates() const noexcept { return candidates_.load(std::memory_order_relaxed); }
    uint64_t tokens() const noexcept { return tokens_.load(std::memory_order_relaxed); }

    // Throws only std::bad_alloc from the scratch map.
    MultKvShadowReport record(const int64_t* ids, size_t n, size_t prefix_hit) {
        const MultKvShadowReport r = count_mult_kv_shadow_candidates(ids, n, prefix_hit, cfg_.match_len_min);
        candidates_.fetch_add(r.repeat_candidates, std::memory_order_relaxed);
        tokens_.fetch_add(r.prompt_tokens, std::memory_order_relaxed);
        return r;
    }

private:
    const bool enabled_;
    const mult_kv::MultiplicityShadowConfig cfg_;
    std::atomic<uint64_t> candidates_{0};
    std::atomic<uint64_t> tokens_{0};
};
// ============================================================================
// Sprint C: Immutable RuntimeConfig Snapshot, ActiveCtl CAS, SSE Cap & Helpers
// ============================================================================

inline constexpr uint64_t kActiveCtlAbortBit      = 1ULL;
inline constexpr uint64_t kActiveCtlCloseThinkBit = 2ULL;
inline constexpr int      kMaxSseViewers          = 4;
inline constexpr size_t   kClmIngestMaxTokens     = 32768u;
inline constexpr size_t   kClmIngestMaxFiles      = 256u;
inline constexpr size_t   kClmIngestMaxRawBytes   = 256u * 1024u;
inline constexpr size_t   kMaxClmIngestQueue      = 256u;
inline constexpr size_t   kClmIngestSliceTokens   = 2048u;

inline int resolve_initial_turbo_tier(bool ngram_draft,
                                      bool clm_spec_enabled,
                                      bool has_clm_files) noexcept {
    const bool clm_on = clm_spec_enabled && has_clm_files;
    return (ngram_draft || clm_on) ? 2 : 1;
}

template <typename ChatOpts>
inline void apply_live_default_effort(ChatOpts& copts,
                                      const std::string& live_default_effort) {
    if (copts.reasoning_effort.empty() && !live_default_effort.empty()) {
        copts.reasoning_effort = live_default_effort;
    }
}

inline bool apply_active_ctl_command(std::atomic<uint64_t>& active_ctl,
                                     uint64_t want_turn_seq,
                                     uint64_t bit) noexcept {
    if (want_turn_seq == 0 || bit == 0) return false;
    uint64_t cur = active_ctl.load(std::memory_order_acquire);
    while (true) {
        if ((cur >> 2) != want_turn_seq) return false;
        if (active_ctl.compare_exchange_weak(
                cur, cur | bit, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
}

inline bool consume_active_ctl_bit(std::atomic<uint64_t>& active_ctl,
                                   uint64_t turn_seq,
                                   uint64_t bit) noexcept {
    if (turn_seq == 0 || bit == 0) return false;
    uint64_t cur = active_ctl.load(std::memory_order_acquire);
    while ((cur >> 2) == turn_seq && (cur & bit) != 0) {
        if (active_ctl.compare_exchange_weak(
                cur, cur & ~bit, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

inline bool check_active_ctl_bit(const std::atomic<uint64_t>& active_ctl,
                                 uint64_t turn_seq,
                                 uint64_t bit) noexcept {
    if (turn_seq == 0) return false;
    const uint64_t cur = active_ctl.load(std::memory_order_relaxed);
    return ((cur >> 2) == turn_seq) && ((cur & bit) != 0);
}

inline bool try_apply_close_think_override(
    std::atomic<uint64_t>& active_ctl,
    uint64_t live_turn_seq,
    bool in_think,
    bool persistent_enabled,
    PersistentVerifyController& persistent_ctrl) noexcept
{
    if (!consume_active_ctl_bit(active_ctl, live_turn_seq, kActiveCtlCloseThinkBit)) {
        return false;
    }
    if (persistent_enabled) {
        persistent_ctrl.disable_for_turn("close_think");
    }
    if (!in_think) return false;
    return true;
}

inline bool try_acquire_sse_viewer(std::atomic<int>& viewers, int max_viewers = kMaxSseViewers) noexcept {
    int cur = viewers.load(std::memory_order_acquire);
    while (cur < max_viewers) {
        if (viewers.compare_exchange_weak(
                cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

class SseViewerGuard {
public:
    SseViewerGuard() = default;
    SseViewerGuard(std::atomic<int>& counter, int max_viewers = kMaxSseViewers) noexcept
        : counter_(try_acquire_sse_viewer(counter, max_viewers) ? &counter : nullptr) {}
    ~SseViewerGuard() noexcept {
        if (counter_) counter_->fetch_sub(1, std::memory_order_acq_rel);
    }
    SseViewerGuard(const SseViewerGuard&) = delete;
    SseViewerGuard& operator=(const SseViewerGuard&) = delete;
    SseViewerGuard(SseViewerGuard&& o) noexcept : counter_(o.counter_) { o.counter_ = nullptr; }
    SseViewerGuard& operator=(SseViewerGuard&& o) noexcept {
        if (this != &o) {
            if (counter_) counter_->fetch_sub(1, std::memory_order_acq_rel);
            counter_ = o.counter_;
            o.counter_ = nullptr;
        }
        return *this;
    }
    bool acquired() const noexcept { return counter_ != nullptr; }
    explicit operator bool() const noexcept { return acquired(); }
private:
    std::atomic<int>* counter_ = nullptr;
};

struct RuntimeConfig {
    uint64_t gen = 1;
    int turbo = 2;                          // 0=T0 M=1, 1=T1 FastMTP, 2=T2 FastMTP+.clm
    bool evict = true;
    bool clm_spec = true;
    bool clm_autosave = true;
    int think_budget = 0;                   // 0 = OFF/unlimited
    std::string default_effort = "high";    // "none"|"low"|"high"|"max"|"persistent"
    float nowait_bias = 0.0f;               // Wave-77B: live default for per-request nowait_bias, finite in [0, 10]
    std::string effort_switch_mode = "exact"; // "exact"|"append"|"cap"|"hybrid"
    uint64_t spill_limit_gib = 0;
    std::string pinned_lora;
    bool living_core_readonly = false;      // strictly ONE-WAY: false -> true only

    nlohmann::json to_json() const {
        return {
            {"gen", gen},
            {"turbo", turbo},
            {"evict", evict},
            {"clm_spec", clm_spec},
            {"clm_autosave", clm_autosave},
            {"think_budget", think_budget},
            {"nowait_bias", nowait_bias},
            {"default_effort", default_effort},
            {"effort_switch_mode", effort_switch_mode},
            {"spill_limit_gib", spill_limit_gib},
            {"pinned_lora", pinned_lora},
            {"living_core_readonly", living_core_readonly}
        };
    }
};

class RuntimeConfigStore {
public:
    explicit RuntimeConfigStore(RuntimeConfig initial = {})
        : snap_(std::make_shared<const RuntimeConfig>(std::move(initial))) {}

    std::shared_ptr<const RuntimeConfig> load() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return snap_;
    }

    void store(RuntimeConfig next) {
        std::lock_guard<std::mutex> lk(mtx_);
        next.gen = (snap_ ? snap_->gen : 0) + 1;
        snap_ = std::make_shared<const RuntimeConfig>(std::move(next));
    }

    // Validates and merges a partial JSON patch into current snapshot.
    // Returns HTTP status (200 ok, 400 validation error, 403 one-way readonly violation).
    static int validate_and_merge(const RuntimeConfig& cur,
                                  const nlohmann::json& patch,
                                  const std::vector<std::string>& loaded_loras,
                                  RuntimeConfig& out,
                                  std::string& err,
                                  bool& pinned_lora_changed,
                                  bool& spill_limit_changed) {
        out = cur;
        err.clear();
        pinned_lora_changed = false;
        spill_limit_changed = false;
        if (!patch.is_object()) {
            err = "Expected JSON object";
            return 400;
        }
        if (patch.contains("turbo")) {
            int64_t tv = 0;
            if (!parse_checked_int(patch["turbo"], 0, 2, tv)) {
                err = "'turbo' must be integer 0 (T0 M=1), 1 (T1 FastMTP), or 2 (T2 FastMTP+.clm)";
                return 400;
            }
            out.turbo = static_cast<int>(tv);
        }
        if (patch.contains("evict")) {
            if (!patch["evict"].is_boolean()) { err = "'evict' must be boolean"; return 400; }
            out.evict = patch["evict"].get<bool>();
        }
        if (patch.contains("clm_spec")) {
            if (!patch["clm_spec"].is_boolean()) { err = "'clm_spec' must be boolean"; return 400; }
            out.clm_spec = patch["clm_spec"].get<bool>();
        }
        if (patch.contains("clm_autosave")) {
            if (!patch["clm_autosave"].is_boolean()) { err = "'clm_autosave' must be boolean"; return 400; }
            out.clm_autosave = patch["clm_autosave"].get<bool>();
        }
        if (patch.contains("think_budget")) {
            int64_t tb = 0;
            if (!parse_checked_int(patch["think_budget"], 0, 65536, tb)) {
                err = "'think_budget' must be integer in [0, 65536] (0 = OFF/unlimited)";
                return 400;
            }
            out.think_budget = static_cast<int>(tb);
        }
        if (patch.contains("nowait_bias")) {
            // Wave-77B: live default for both chat endpoints; an explicit per-request body value still wins.
            if (!patch["nowait_bias"].is_number()) {
                err = "'nowait_bias' must be a finite number in [0, 10]";
                return 400;
            }
            const double nb = patch["nowait_bias"].get<double>();
            if (!std::isfinite(nb) || nb < 0.0 || nb > 10.0) {
                err = "'nowait_bias' must be a finite number in [0, 10]";
                return 400;
            }
            out.nowait_bias = static_cast<float>(nb);
        }
        if (patch.contains("default_effort")) {
            if (!patch["default_effort"].is_string()) {
                err = "'default_effort' must be string";
                return 400;
            }
            std::string ef = patch["default_effort"].get<std::string>();
            for (char& c : ef) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ef != "none" && ef != "low" && ef != "high" && ef != "max" && ef != "persistent") {
                err = "'default_effort' must be one of: none, low, high, max, persistent";
                return 400;
            }
            out.default_effort = std::move(ef);
        }
        if (patch.contains("effort_switch_mode")) {
            if (!patch["effort_switch_mode"].is_string()) {
                err = "'effort_switch_mode' must be string";
                return 400;
            }
            std::string em = patch["effort_switch_mode"].get<std::string>();
            for (char& c : em) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (em != "exact" && em != "append" && em != "cap" && em != "hybrid") {
                err = "'effort_switch_mode' must be one of: exact, append, cap, hybrid";
                return 400;
            }
            out.effort_switch_mode = std::move(em);
        }
        if (patch.contains("spill_limit_gib")) {
            int64_t sg = 0;
            if (!parse_checked_int(patch["spill_limit_gib"], 1, 16384, sg)) {
                err = "'spill_limit_gib' must be integer in [1, 16384]";
                return 400;
            }
            if (static_cast<uint64_t>(sg) != cur.spill_limit_gib) {
                out.spill_limit_gib = static_cast<uint64_t>(sg);
                spill_limit_changed = true;
            }
        }
        if (patch.contains("pinned_lora")) {
            if (!patch["pinned_lora"].is_string() && !patch["pinned_lora"].is_null()) {
                err = "'pinned_lora' must be string or null";
                return 400;
            }
            const std::string nl = patch["pinned_lora"].is_null() ? std::string{} : patch["pinned_lora"].get<std::string>();
            if (!nl.empty() &&
                std::find(loaded_loras.begin(), loaded_loras.end(), nl) == loaded_loras.end()) {
                err = "Unknown runtime LoRA adapter '" + nl + "'";
                return 400;
            }
            if (nl != cur.pinned_lora) {
                out.pinned_lora = nl;
                pinned_lora_changed = true;
            }
        }
        if (patch.contains("living_core_readonly")) {
            if (!patch["living_core_readonly"].is_boolean()) {
                err = "'living_core_readonly' must be boolean";
                return 400;
            }
            const bool want_ro = patch["living_core_readonly"].get<bool>();
            if (cur.living_core_readonly && !want_ro) {
                err = "living_core_readonly is strictly one-way (cannot unlock true -> false live)";
                return 403;
            }
            out.living_core_readonly = cur.living_core_readonly || want_ro;
        }
        return 200;
    }

private:
    static bool parse_checked_int(const nlohmann::json& v, int64_t lo, int64_t hi, int64_t& out) noexcept {
        if (v.is_number_unsigned()) {
            const uint64_t uv = v.get<uint64_t>();
            if (hi < 0 || uv > static_cast<uint64_t>(hi)) return false;
            const int64_t sv = static_cast<int64_t>(uv);
            if (sv < lo) return false;
            out = sv;
            return true;
        }
        if (v.is_number_integer()) {
            const int64_t sv = v.get<int64_t>();
            if (sv < lo || sv > hi) return false;
            out = sv;
            return true;
        }
        return false;
    }

    mutable std::mutex mtx_;
    std::shared_ptr<const RuntimeConfig> snap_;
};

// Bounded per-file tag registry for workspace -> .clm rev invalidation (spec_len = 0).
class ClmWorkspaceIngestTracker {
public:
    struct FileState {
        std::string rev;
        std::vector<ClmRecordKey> keys;
    };

    static constexpr size_t kMaxTrackedFiles = 4096;
    static constexpr size_t kMaxKeysPerFile = 32768;

    // Replaces tracked keys for (scope_id, path). Returns keys that were in the prior
    // revision (when `rev` changed) and were NOT rewritten in `new_keys`.
    std::vector<ClmRecordKey> update_file(uint8_t scope_id,
                                          const std::string& path,
                                          const std::string& rev,
                                          std::vector<ClmRecordKey> new_keys) {
        auto dedup_and_cap = [](std::vector<ClmRecordKey>& vec) {
            std::vector<ClmRecordKey> out;
            out.reserve(std::min(vec.size(), kMaxKeysPerFile));
            std::unordered_map<uint64_t, std::vector<uint8_t>> seen;
            seen.reserve(std::min(vec.size(), kMaxKeysPerFile) + 1);
            for (const auto& k : vec) {
                auto& lens = seen[k.tag64];
                bool dup = false;
                for (uint8_t l : lens) {
                    if (l == k.suffix_len) { dup = true; break; }
                }
                if (dup) continue;
                lens.push_back(k.suffix_len);
                out.push_back(k);
            }
            if (out.size() > kMaxKeysPerFile) {
                const size_t drop = out.size() - kMaxKeysPerFile;
                out.erase(out.begin(), out.begin() + static_cast<ptrdiff_t>(drop));
            }
            vec = std::move(out);
        };

        std::lock_guard<std::mutex> lk(mtx_);
        const std::string key = std::to_string(scope_id) + ':' + path;
        std::vector<ClmRecordKey> stale;
        auto it = files_.find(key);
        if (it != files_.end()) {
            const bool rev_changed = !rev.empty() && it->second.rev != rev;
            if (rev_changed && !it->second.keys.empty()) {
                std::unordered_map<uint64_t, std::vector<uint8_t>> kept;
                kept.reserve(new_keys.size() + 1);
                for (const auto& nk : new_keys) kept[nk.tag64].push_back(nk.suffix_len);
                for (const auto& ok : it->second.keys) {
                    auto kit = kept.find(ok.tag64);
                    bool found = false;
                    if (kit != kept.end()) {
                        for (uint8_t l : kit->second) {
                            if (l == ok.suffix_len) { found = true; break; }
                        }
                    }
                    if (!found) {
                        stale.push_back(ok);
                    }
                }
            }
            it->second.rev = rev;
            if (rev_changed) {
                dedup_and_cap(new_keys);
                it->second.keys = std::move(new_keys);
            } else {
                it->second.keys.insert(it->second.keys.end(), new_keys.begin(), new_keys.end());
                dedup_and_cap(it->second.keys);
            }
        } else {
            if (files_.size() >= kMaxTrackedFiles) {
                files_.erase(files_.begin());
            }
            dedup_and_cap(new_keys);
            files_.emplace(key, FileState{rev, std::move(new_keys)});
        }
        return stale;
    }

private:
    std::mutex mtx_;
    std::unordered_map<std::string, FileState> files_;
};

// Shared testable helpers for Pillar #3 / M1 HTTP contracts.
inline bool resolve_per_request_effort_mode(
    const std::string& header_value,
    const nlohmann::json& body,
    std::optional<EffortSwitchMode>& out_mode,
    std::string& err_out)
{
    out_mode.reset();
    err_out.clear();
    if (!header_value.empty()) {
        EffortSwitchMode m = EffortSwitchMode::Exact;
        if (!try_parse_effort_switch_mode(header_value, m)) {
            err_out = "Invalid X-MegaSlot-Effort-Switch header (expected exact|cap|append|hybrid)";
            return false;
        }
        out_mode = m;
        return true;
    }
    if (body.is_object() && body.contains("effort_switch_mode")) {
        if (!body["effort_switch_mode"].is_string()) {
            err_out = "'effort_switch_mode' must be a string (exact|cap|append|hybrid)";
            return false;
        }
        EffortSwitchMode m = EffortSwitchMode::Exact;
        if (!try_parse_effort_switch_mode(body["effort_switch_mode"].get<std::string>(), m)) {
            err_out = "Invalid 'effort_switch_mode' (expected exact|cap|append|hybrid)";
            return false;
        }
        out_mode = m;
    }
    return true;
}

template <typename ServerT>
inline void register_web_ui_routes(ServerT& svr, bool no_web_ui) {
    if (no_web_ui) {
        auto disabled_ui = [](const auto&, auto& res) {
            res.status = 404;
            res.set_content("{\"error\":\"web_ui_disabled\"}", "application/json");
        };
        svr.Get("/", disabled_ui);
        svr.Get("/ui", disabled_ui);
    } else {
        auto serve_web_ui = [](const auto&, auto& res) {
            const auto html = web_ui_html();
            res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
        };
        svr.Get("/", serve_web_ui);
        svr.Get("/ui", serve_web_ui);
    }
}

struct Slot0HttpResult {
    int http_status = 200;
    nlohmann::json body;
};

template <typename StatusFn, typename ApplyFn>
inline Slot0HttpResult handle_slot0_post(
    const std::string& raw_body,
    bool loaded,
    float saved_alpha,
    PriorityTurnGate& gate,
    int busy_timeout_ms,
    StatusFn&& status_fn,
    ApplyFn&& apply_fn)
{
    if (!loaded) {
        return {400, nlohmann::json{
            {"ok", false},
            {"error", "No --lora-slot0 adapter loaded at startup"},
            {"slot0", status_fn()}
        }};
    }
    nlohmann::json body = nlohmann::json::object();
    if (!raw_body.empty()) {
        try {
            body = nlohmann::json::parse(raw_body);
        } catch (const std::exception& e) {
            return {400, nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}};
        }
    }
    if (!body.is_object()) {
        return {400, nlohmann::json{{"ok", false}, {"error", "Expected JSON object"}}};
    }
    bool has_enabled = body.contains("enabled");
    bool has_alpha = body.contains("alpha");
    if (!has_enabled && !has_alpha) {
        return {400, nlohmann::json{{"ok", false}, {"error", "Expected 'alpha' and/or 'enabled'"}}};
    }
    bool enabled = true;
    if (has_enabled) {
        if (!body["enabled"].is_boolean()) {
            return {400, nlohmann::json{{"ok", false}, {"error", "'enabled' must be a boolean"}}};
        }
        enabled = body["enabled"].get<bool>();
    }
    float target_alpha = 0.0f;
    if (has_alpha) {
        if (!body["alpha"].is_number()) {
            return {400, nlohmann::json{{"ok", false}, {"error", "'alpha' must be a number in [0.0, 1.15]"}}};
        }
        const double dv = body["alpha"].get<double>();
        const float av = static_cast<float>(dv);
        if (!std::isfinite(dv) || !is_valid_slot0_alpha(av)) {
            return {400, nlohmann::json{{"ok", false}, {"error", "'alpha' must be in [0.0, 1.15]"}}};
        }
        target_alpha = enabled ? av : 0.0f;
    } else {
        target_alpha = enabled ? (saved_alpha > 0.0f ? saved_alpha : 1.0f) : 0.0f;
    }
    auto lease = gate.acquire_for(RequestPriority::High, nullptr, busy_timeout_ms);
    if (!lease) {
        return {409, nlohmann::json{
            {"ok", false},
            {"pending", false},
            {"error", "Engine busy — retry slot0 update"}
        }};
    }
    const bool ok = apply_fn(target_alpha);
    return {ok ? 200 : 400, nlohmann::json{{"ok", ok}, {"slot0", status_fn()}}};
}

// Standalone testable EffortSwitch resolution helper (mirrors NemoChonkHttpServer).
struct EffortSwitchOutcome {
    std::vector<uint8_t> layout;
    std::string effective_effort;
    std::string header_value;
    int cap_think_budget = 0;
    bool used_exact_fallback = false;
};

inline EffortSwitchOutcome resolve_effort_switch_policy(
    EffortLog& log,
    const std::vector<uint64_t>& keys,
    const std::string& eff_norm,
    EffortSwitchMode mode,
    int max_tokens,
    int max_to_high_cap = -1)
{
    EffortSwitchOutcome er;
    er.effective_effort = eff_norm;
    if (mode == EffortSwitchMode::Exact) {
        log.record_exact_layout(keys, effort_string_to_id(eff_norm));
        er.header_value = format_effort_response_header(eff_norm, "exact");
        return er;
    }

    const uint8_t want_id = effort_string_to_id(eff_norm);
    const int eff_max_to_high = (max_to_high_cap > 0) ? max_to_high_cap : resolve_max_to_high_cap_tokens();
    auto compute_cap_budget = [&](uint8_t want, uint8_t active) -> int {
        if (want >= active) return 0;
        if (want == 0u) return 1; // 0 means unlimited in ThinkBudget
        if (want == 1u) return kEffortLowThinkCapTokens;
        if (active == 3u && want == 2u) return eff_max_to_high;
        return std::max(1, hf::effort_think_budget(eff_norm, max_tokens));
    };

    if (mode == EffortSwitchMode::Hybrid) {
        EffortLog::Layout existing;
        if (!log.peek_latest_layout(keys, existing) || existing.empty()) {
            log.record_exact_layout(keys, want_id);
            er.layout.assign(keys.size(), want_id);
            er.header_value = format_effort_response_header(eff_norm, "exact");
            return er;
        }
        const uint8_t latest_id = existing.back();
        if (want_id > latest_id) {
            // Exceeds active header effort: fall back cleanly to exact re-prefill!
            log.record_exact_layout(keys, want_id);
            er.used_exact_fallback = true;
            er.header_value = format_effort_response_header(eff_norm, "exact");
            return er;
        }
        er.layout = existing;
        er.layout.resize(keys.size(), latest_id);
        if (want_id < latest_id) {
            er.cap_think_budget = compute_cap_budget(want_id, latest_id);
            er.header_value = format_effort_response_header(eff_norm, "capped");
        } else {
            er.header_value = format_effort_response_header(eff_norm, "unchanged");
        }
        return er;
    }

    // EffortSwitchMode::Cap: compare against LATEST effort header (l.back()), report truthfully!
    er.layout = log.lookup_cap_layout(keys, want_id);
    const uint8_t latest_id = er.layout.empty() ? want_id : er.layout.back();
    if (want_id < latest_id) {
        er.cap_think_budget = compute_cap_budget(want_id, latest_id);
        er.header_value = format_effort_response_header(eff_norm, "capped");
    } else if (want_id == latest_id) {
        er.header_value = format_effort_response_header(eff_norm, "unchanged");
    } else {
        er.effective_effort = effort_id_to_string(latest_id);
        er.header_value = format_effort_response_header(eff_norm, "re-prefill-required");
    }
    return er;
}

// Pure testable helpers for Session-Slots Stufe 1 HTTP integration.
inline std::string make_scheduler_session_key(
    const std::string& client_name,
    bool is_anthropic,
    const std::vector<int64_t>& prompt_ids,
    const std::string& explicit_session_id = {})
{
    const std::string base = client_name.empty()
        ? (is_anthropic ? "anthropic-api" : "openai-api")
        : client_name;
    const size_t prefix_n = std::min(prompt_ids.size(), size_t{256});
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < prefix_n; ++i) {
        uint64_t v = static_cast<uint64_t>(prompt_ids[i]);
        for (int b = 0; b < 8; ++b) {
            h ^= (v & 0xFFu);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
    // Wave-81 Astra §8.3: fold client-bound X-MegaSlot-Session header for fairness ONLY
    // (never used as cache proof). Trimmed, bounded to 128 bytes; omitted header stays identical.
    size_t s_lo = 0;
    size_t s_hi = explicit_session_id.size();
    while (s_lo < s_hi && static_cast<unsigned char>(explicit_session_id[s_lo]) <= ' ') ++s_lo;
    while (s_hi > s_lo && static_cast<unsigned char>(explicit_session_id[s_hi - 1]) <= ' ') --s_hi;
    if (s_hi > s_lo) {
        const size_t s_len = std::min<size_t>(s_hi - s_lo, 128u);
        // Domain separator prevents collision with raw token-prefix hashes.
        static constexpr uint8_t kSep[4] = {0xFFu, 0x53u, 0x45u, 0x53u};
        for (uint8_t sb : kSep) {
            h ^= sb;
            h *= 1099511628211ULL;
        }
        uint64_t len64 = static_cast<uint64_t>(s_len);
        for (int b = 0; b < 8; ++b) {
            h ^= (len64 & 0xFFu);
            h *= 1099511628211ULL;
            len64 >>= 8;
        }
        for (size_t i = 0; i < s_len; ++i) {
            unsigned char ch = static_cast<unsigned char>(explicit_session_id[s_lo + i]);
            if (ch < 0x20u || ch == 0x7Fu) ch = '_';
            h ^= ch;
            h *= 1099511628211ULL;
        }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string suffix(16, '0');
    for (int i = 15; i >= 0; --i) {
        suffix[static_cast<size_t>(i)] = kHex[h & 0xFu];
        h >>= 4;
    }
    return base + ":" + suffix;
}

struct ToolWaitGuestOutcome {
    bool run_as_guest = false;
    bool protect_primary = false;
    bool is_primary_resume = false;
    bool slot_admitted = false;
    int slot_id = -1;
    uint64_t evicted_primary_bytes = 0;
    ArbitrateDecision decision = ArbitrateDecision::RunPrimary;
};

inline ToolWaitGuestOutcome evaluate_tool_wait_guest_policy(
    ToolWaitArbitrator& arb,
    const std::string& session_id,
    bool is_primary_continuation,
    bool is_guest_eligible,
    uint64_t estimated_budget_bytes,
    uint64_t now_ms,
    size_t total_tokens = 0)
{
    ToolWaitGuestOutcome out;
    const auto pre = arb.status(now_ms);
    if (!pre.enabled || !pre.tool_wait_hot || pre.primary_session_id.empty()) {
        return out;
    }
    if (is_primary_continuation || session_id == pre.primary_session_id) {
        out.is_primary_resume = true;
        out.protect_primary = true;
        out.evicted_primary_bytes = 0;
        out.decision = ArbitrateDecision::ResumePrimary;
        return out;
    }
    const bool fits_guest_token_cap =
        (total_tokens <= static_cast<size_t>(SessionParkingPolicy::kGuestMaxTotalTokens));
    ToolWaitArbitrator::IncomingRequest req;
    req.session_id = session_id;
    req.label = session_id;
    req.priority = is_guest_eligible ? SessionPriorityClass::Background : SessionPriorityClass::Interactive;
    req.is_tool_continuation = false;
    req.is_guest_eligible = is_guest_eligible && fits_guest_token_cap;
    req.estimated_budget_bytes = estimated_budget_bytes;
    const auto ar = arb.admit_request(req, now_ms);
    out.decision = ar.decision;
    out.slot_id = ar.slot_id;
    out.slot_admitted = (ar.slot_id >= 0);
    out.protect_primary = ar.primary_protected;
    out.evicted_primary_bytes = ar.evicted_primary_bytes;
    // Only route genuinely small, guest-eligible requests (<= kGuestMaxTotalTokens) through
    // guest mode. Oversized or non-eligible requests fall through cleanly to ResumeParked /
    // StartNew, which park the primary losslessly without dropping the secondary's prefill.
    out.run_as_guest =
        (ar.decision == ArbitrateDecision::RunNonEvictingGuest) && fits_guest_token_cap;
    return out;
}

template <typename Eng, typename EvalPrefillFn>
inline void run_warm_prefill_once(
    Eng& eng,
    const std::vector<int32_t>& prompt_ids32,
    const std::vector<int64_t>& prompt_ids,
    const NemoChonkPrefillPlan& prefill_plan,
    const std::vector<int>& cache_breakpoints,
    bool boundary_cancel_only,
    const std::function<bool()>& cancel_check,
    EvalPrefillFn&& eval_prefill_fn,
    NemoChonkWarmResult& wres,
    const omni::EmbedOverrideTable* mm_overrides = nullptr)
{
    auto pin_boundaries = [&](const int64_t* ids, size_t len, const std::vector<int>& bps) {
        if constexpr (requires { eng.pin_prefix_boundaries(ids, len, bps, mm_overrides); }) {
            (void)eng.pin_prefix_boundaries(ids, len, bps, mm_overrides);
        } else {
            (void)eng.pin_prefix_boundaries(ids, len, bps);
        }
    };
    const int suf_len = static_cast<int>(prompt_ids.size() - prefill_plan.eval_start);
    if (suf_len <= 0) {
        eng.capture_prefix_snapshot();
        if (!cache_breakpoints.empty()) {
            pin_boundaries(prompt_ids.data(), prompt_ids.size(), cache_breakpoints);
        }
        wres.committed_tokens = prompt_ids.size();
        return;
    }

    try {
        eval_prefill_fn(
            prompt_ids32.data() + prefill_plan.eval_start,
            prompt_ids.data() + prefill_plan.eval_start,
            suf_len,
            static_cast<int>(prefill_plan.eval_start),
            cancel_check,
            boundary_cancel_only);
        const size_t reused = static_cast<size_t>(std::max(0, eng.last_prefill_reused()));
        wres.prefix_hit_tokens = std::max(wres.prefix_hit_tokens, std::min(reused, prompt_ids.size()));
        wres.committed_tokens = prompt_ids.size();
        eng.capture_prefix_snapshot();
        if (!cache_breakpoints.empty()) {
            pin_boundaries(prompt_ids.data(), prompt_ids.size(), cache_breakpoints);
        }
    } catch (const NemoChonkCancelled&) {
        const size_t reused = static_cast<size_t>(std::max(0, eng.last_prefill_reused()));
        wres.prefix_hit_tokens = std::max(wres.prefix_hit_tokens, std::min(reused, prompt_ids.size()));
        if (boundary_cancel_only) {
            const int cur_i = eng.current_seq_len();
            const size_t committed = (cur_i > 0) ? static_cast<size_t>(cur_i) : 0;
            if (committed > 0) {
                eng.capture_prefix_snapshot();
                if (!cache_breakpoints.empty()) {
                    std::vector<int> done_bps;
                    for (int bp : cache_breakpoints) {
                        if (bp > 0 && static_cast<size_t>(bp) <= committed) {
                            done_bps.push_back(bp);
                        }
                    }
                    if (!done_bps.empty()) {
                        pin_boundaries(prompt_ids.data(), committed, done_bps);
                    }
                }
            }
            wres.committed_tokens = committed;
            wres.chunk_preempted = true;
            wres.cached = (committed > 0);
        }
        wres.aborted = true;
    }
}

template <typename EvalChunkFn, typename CaptureFn>
inline size_t run_chunk_granular_warm(
    size_t start_pos,
    size_t total_end,
    size_t chunk_size,
    const std::function<bool()>& cancel_check,
    EvalChunkFn&& eval_chunk,
    CaptureFn&& capture_boundary,
    WarmChunkPreemptGuard* out_guard = nullptr)
{
    WarmChunkPreemptGuard local_guard(chunk_size);
    WarmChunkPreemptGuard& g = out_guard ? *out_guard : local_guard;
    g.begin(start_pos, total_end);
    while (true) {
        if (cancel_check && cancel_check()) {
            g.request_cancel();
        }
        const size_t chunk_len = g.begin_next_chunk();
        if (chunk_len == 0) {
            break;
        }
        const size_t chunk_start = g.committed_end();
        const bool ok = eval_chunk(chunk_start, chunk_len);
        if (cancel_check && cancel_check()) {
            g.request_cancel();
        }
        const WarmChunkAction act = g.on_chunk_completed(chunk_len, ok);
        if (act == WarmChunkAction::CommitAndYield || act == WarmChunkAction::CommitAndFinish) {
            break;
        }
    }
    if (g.gdp_valid_at_boundary() && g.committed_end() > start_pos) {
        capture_boundary(g.committed_end());
    }
    return g.committed_end();
}

// Standalone OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/1.1 + SSE server
// backed by NemoChonkEngine (Mistral-5 hybrid GDP + DSA + Shortcut-MoE + MTP).
// ============================================================================
// Upstream Ops Endpoints Helpers (/v1/tokenize, /api/logs, /api/queue)
// ============================================================================

inline constexpr size_t kDefaultServerLogCapacity = 256;

class ServerLogRingBuffer {
public:
    explicit ServerLogRingBuffer(size_t capacity = kDefaultServerLogCapacity)
        : cap_(std::max<size_t>(1, capacity)) {}

    void push(const char* event_name, const nlohmann::json& fields = nlohmann::json::object()) {
        nlohmann::json j = fields.is_object() ? fields : nlohmann::json::object();
        j["event"] = (event_name && event_name[0] != '\0') ? event_name : "log";
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t seq = ++next_seq_;
        if (!j.contains("seq")) j["seq"] = seq;
        if (!j.contains("ts")) j["ts"] = static_cast<int64_t>(std::time(nullptr));
        if (entries_.size() >= cap_) entries_.pop_front();
        entries_.push_back(std::move(j));
    }

    void push_line(std::string line, const char* event_name = "log") {
        nlohmann::json f = {{"message", std::move(line)}};
        push(event_name, f);
    }

    nlohmann::json snapshot(size_t limit = 0) const {
        std::lock_guard<std::mutex> lk(mtx_);
        nlohmann::json arr = nlohmann::json::array();
        const size_t n = entries_.size();
        const size_t take = (limit == 0 || limit >= n) ? n : std::min(limit, cap_);
        const size_t start = n - take;
        for (size_t i = start; i < n; ++i) {
            arr.push_back(entries_[i]);
        }
        return arr;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return entries_.size();
    }

    size_t capacity() const noexcept { return cap_; }

    uint64_t total_pushed() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return next_seq_;
    }

private:
    size_t cap_;
    mutable std::mutex mtx_;
    std::deque<nlohmann::json> entries_;
    uint64_t next_seq_ = 0;
};

inline size_t parse_logs_limit_param(const std::string& raw, size_t max_capacity = kDefaultServerLogCapacity) noexcept {
    if (raw.empty() || max_capacity == 0) return 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != '\0' || val <= 0) return 0;
    return static_cast<size_t>(std::min<long long>(val, static_cast<long long>(max_capacity)));
}

struct TokenizeRequest {
    std::string text;
    bool add_special_tokens = false;
    bool is_messages = false;
    nlohmann::json messages = nlohmann::json::array();
    nlohmann::json tools = nlohmann::json::array();
};

inline bool parse_tokenize_request(
    const nlohmann::json& body,
    TokenizeRequest& out,
    std::string& out_error)
{
    out = TokenizeRequest{};
    out_error.clear();
    if (!body.is_object()) {
        out_error = "Request body must be a JSON object";
        return false;
    }
    if (body.contains("add_special_tokens")) {
        if (!body["add_special_tokens"].is_boolean()) {
            out_error = "\"add_special_tokens\" must be a boolean";
            return false;
        }
        out.add_special_tokens = body["add_special_tokens"].get<bool>();
    }
    if (body.contains("messages")) {
        if (!body["messages"].is_array()) {
            out_error = "\"messages\" must be a JSON array";
            return false;
        }
        out.is_messages = true;
        out.messages = body["messages"];
        if (body.contains("tools") && body["tools"].is_array()) {
            out.tools = body["tools"];
        }
        return true;
    }
    for (const char* key : {"text", "content", "prompt"}) {
        auto it = body.find(key);
        if (it != body.end()) {
            if (!it->is_string()) {
                out_error = std::string("\"") + key + "\" must be a string";
                return false;
            }
            out.text = it->get<std::string>();
            return true;
        }
    }
    out_error = "Missing required field: expected \"text\", \"content\", \"prompt\", or \"messages\"";
    return false;
}

inline nlohmann::json build_tokenize_response(
    const std::vector<int64_t>& ids,
    const std::string& model_id)
{
    return {
        {"tokens", ids},
        {"count", ids.size()},
        {"model", model_id}
    };
}

struct ServerQueueSnapshot {
    bool busy = false;
    size_t queue_depth = 0;
    size_t queue_high = 0;
    size_t queue_normal = 0;
    size_t queue_background = 0;
    uint64_t active_req_id = 0;
    std::string active_phase = "idle";
    int waiting_real_requests = 0;
    bool prefill_srpt = true;
    int srpt_aging_ms = 2000;
};

inline const char* server_phase_name(int phase) noexcept {
    if (phase == 1) return "prefill";
    if (phase == 2) return "decode";
    return "idle";
}

inline nlohmann::json build_queue_snapshot_json(const ServerQueueSnapshot& s) {
    return {
        {"busy", s.busy},
        {"queue_depth", s.queue_depth},
        {"queue_high", s.queue_high},
        {"queue_normal", s.queue_normal},
        {"queue_background", s.queue_background},
        {"active_req_id", s.active_req_id},
        {"active_phase", s.active_phase},
        {"waiting_real_requests", s.waiting_real_requests},
        {"prefill_srpt", s.prefill_srpt},
        {"srpt_aging_ms", s.srpt_aging_ms}
    };
}

// ============================================================================
// W19-B3: Shared-Prefix Micro-Batch Coalescing (identical-prompt cohorts, B = 2..8)
// ============================================================================
inline constexpr int kBatchCoalesceMaxMs = 20;
inline constexpr int kBatchCoalesceMaxSlots = 8;
inline constexpr size_t kLiveExactReuseMinPromptTokens = 16;

inline int resolve_batch_coalesce_ms(const char* raw = nullptr) noexcept {
    const char* s = raw ? raw : hf::env::get("NEFON_BATCH_COALESCE_MS");
    if (!s || !s[0]) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || v <= 0) return 0;
    return static_cast<int>(std::min<long>(v, static_cast<long>(kBatchCoalesceMaxMs)));
}

inline uint64_t batch_cohort_mix64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 29);
}

inline uint64_t batch_cohort_key(const std::vector<int64_t>& prompt_tokens,
                                 const std::string& lora_name,
                                 int lora_phase,
                                 int decensor_mode,
                                 int priority,
                                 bool start_in_think,
                                 const std::string& reasoning_effort) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        h = batch_cohort_mix64(
            h, static_cast<uint64_t>(prompt_tokens[i]) ^ (static_cast<uint64_t>(i) * 0xD6E8FEB86659FD93ULL));
    }
    h = batch_cohort_mix64(h, static_cast<uint64_t>(lora_name.size()));
    for (unsigned char c : lora_name) h = batch_cohort_mix64(h, c);
    h = batch_cohort_mix64(h, static_cast<uint64_t>(lora_phase));
    h = batch_cohort_mix64(h, static_cast<uint64_t>(decensor_mode));
    h = batch_cohort_mix64(h, static_cast<uint64_t>(priority));
    h = batch_cohort_mix64(h, start_in_think ? 1u : 0u);
    for (unsigned char c : reasoning_effort) h = batch_cohort_mix64(h, c);
    return h;
}

inline const char* format_batch_mode(bool is_hetero, int batch_size) noexcept {
    if (batch_size <= 1) return "solo";
    if (is_hetero) {
        if (batch_size <= 2) return "hetero_b2";
        if (batch_size <= 4) return "hetero_b4";
        return "hetero_b8";
    }
    if (batch_size <= 2) return "cohort_b2";
    if (batch_size <= 4) return "cohort_b4";
    return "cohort_b8";
}

inline bool parse_hetero_studio_batch_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_HETERO_STUDIO_BATCH");
    if (!v || !v[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

inline bool parse_b4_studio_turbo_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_STUDIO_TURBO");
    if (!v || !v[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

inline bool parse_b4_persistent_batch_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_PERSISTENT_BATCH");
    return batch_unlock::parse_bool_flag(v, false);
}

inline constexpr bool b4_persistent_batch_gate_active(
    bool hetero_studio_batch,
    bool b4_studio_turbo,
    bool b4_persistent_batch) noexcept
{
    return hetero_studio_batch && b4_studio_turbo && b4_persistent_batch;
}

inline bool parse_b4_persistent_bmtp_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_PERSISTENT_BMTP");
    return batch_unlock::parse_bool_flag(v, false);
}

inline constexpr bool b4_persistent_bmtp_gate_active(
    bool hetero_studio_batch,
    bool b4_studio_turbo,
    bool b4_persistent_batch,
    bool b4_persistent_bmtp) noexcept
{
    return b4_persistent_batch_gate_active(hetero_studio_batch, b4_studio_turbo, b4_persistent_batch) &&
           b4_persistent_bmtp;
}

inline bool parse_batch_shared_cow_prefix_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_BATCH_SHARED_COW_PREFIX");
    if (!v || !v[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

// WAVE-145-B (N96-H41A): opt-in guarded CoW-under-interleave 4-state FSM (Bool, default "0").
// Requires NEFON_BATCH_SHARED_COW_PREFIX=1 (it is the interleave-safe extension of that tree).
inline bool parse_batch_cow_interleave_fsm_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_BATCH_COW_INTERLEAVE_FSM");
    return batch_unlock::parse_bool_flag(v, false);
}

// WAVE-145-B (INV-H30B): opt-in CCD0 EPOCH_TAGGED_RCU shared repo suffix-trie live wiring (Bool, default "0").
inline bool parse_b4_vcache_shared_rcu_trie_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_VCACHE_SHARED_RCU_TRIE");
    return batch_unlock::parse_bool_flag(v, false);
}

// Wave-153-E: opt-in oMLX #7347 adaptation flags (all strict fail-closed default "0").
inline bool parse_b4_block_verify_2403_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_BLOCK_VERIFY_2403");
    return batch_unlock::parse_bool_flag(v, false);
}
inline bool parse_b4_tool_text_unescape_copy_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_TOOL_TEXT_UNESCAPE_COPY");
    return batch_unlock::parse_bool_flag(v, false);
}
inline bool parse_b4_mtp_copy_follow_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_MTP_COPY_FOLLOW");
    return batch_unlock::parse_bool_flag(v, false);
}
inline bool parse_schnellspur_v2_wide_256_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_SCHNELLSPUR_V2_WIDE_256");
    return batch_unlock::parse_bool_flag(v, false);
}
// Wave-153-C / Wave-154-B: opt-in SIEVE_GHOST KV/prefix eviction tracker (default "0").
inline bool parse_kv_sieve_ghost_evict_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_KV_SIEVE_GHOST_EVICT");
    return batch_unlock::parse_bool_flag(v, false);
}

inline bool parse_pro7_async_opticpak_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_PRO7_ASYNC_OPTICPAK");
    return batch_unlock::parse_bool_flag(v, false);
}

inline bool parse_batch_hugepage_and_unlock_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_BATCH_HUGEPAGE_AND_UNLOCK");
    return batch_unlock::parse_bool_flag(v, false);
}

inline bool parse_b4_allow_shared_lora_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_B4_ALLOW_SHARED_LORA");
    return batch_unlock::parse_bool_flag(v, false);
}
namespace b4_splice {
inline bool enabled() noexcept {
    static const bool on = batch_unlock::parse_bool_flag(hf::env::get("NEFON_B4_SPECSPLICE_K4"), false);
    return on;
}
inline bool skip_mtp_with_ema_enabled() noexcept {
    static const bool on = batch_unlock::parse_bool_flag(hf::env::get("NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA"), false);
    return on;
}
inline std::atomic<uint64_t> steps{}, slots{}, skipped{}, drafted{}, accepted{};

// Wave-134-A: all three knobs default to the W132-B behavior.  The integer
// parser is strict about trailing garbage and clamps to the registry ranges.
inline int parse_b4_splice_int_env(const char* raw, int def, int lo, int hi) noexcept {
    if (!raw || !raw[0]) return def;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return def;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}

struct Config {
    int min_anchor = 4;
    int prompt_window = 16384;
    bool allow_k1 = false;

    static Config from_env() noexcept {
        Config c;
        c.min_anchor = parse_b4_splice_int_env(
            hf::env::get("NEFON_B4_SPECSPLICE_MIN_ANCHOR"), 4, 2, 6);
        c.prompt_window = parse_b4_splice_int_env(
            hf::env::get("NEFON_B4_SPECSPLICE_PROMPT_WINDOW"), 16384, 4096, 131072);
        c.allow_k1 = batch_unlock::parse_bool_flag(
            hf::env::get("NEFON_B4_SPECSPLICE_ALLOW_K1"), false);
        return c;
    }
};

struct History {
    specsplice_k12::BoundedSuffixAnchorTable index;
    std::vector<int64_t> ids;
    Config config;

    History(const std::vector<int64_t>& prompt, int max_new,
            Config cfg = Config::from_env())
        : config(cfg) {
        const size_t window = static_cast<size_t>(
            std::clamp(config.prompt_window, 4096, 131072));
        const size_t n = std::min(window, prompt.size());
        ids.reserve(std::min<size_t>(262144, n + static_cast<size_t>(max_new)));
        ids.assign(prompt.end() - n, prompt.end());
        index.sync(ids);
    }

    void append(int64_t tok) {
        if (ids.size() == ids.capacity()) return;
        ids.push_back(tok);
        index.sync(ids);
    }

    template<class Stop>
    int lookup(int limit, int64_t open, int64_t close, int64_t eos, Stop stop, int64_t* out) const {
        // Fail closed on exceptionally long generations rather than querying a stale tail.
        if (limit < 1 || ids.size() == ids.capacity()) return 0;
        int32_t buf[4]{};
        const int n = index.query_longest_continuation(
            ids.data(), ids.size(), config.min_anchor, specsplice_k12::kAnchorMaxN,
            std::min(limit, 4), buf);
        const int k = apply_speculative_phase_barrier(buf, n, open, close, eos, stop);
        if (k < (config.allow_k1 ? 1 : 2)) return 0;
        std::copy_n(buf, k, out);
        return k;
    }
};

struct Round {
    NemoChonkEngine::BatchMtpDraftResult suffix{};
    bool skip = false;
    Config config;

    Round() : config(Config::from_env()) {}
    explicit Round(Config cfg) : config(cfg) {}

    template<class Draft>
    NemoChonkEngine::BatchMtpDraftResult select(
        int B, int budget, bool keep_shape, Draft mtp) {
        return select(B, budget, keep_shape, std::move(mtp), config);
    }

    template<class Draft>
    NemoChonkEngine::BatchMtpDraftResult select(
        int B, int budget, bool keep_shape, Draft mtp, Config cfg) {
        skip = !keep_shape && budget >= 2 * B;
        for (int b = 0; b < B; ++b) skip = skip && suffix.draft_k[b] >= 2;
        auto result = skip ? NemoChonkEngine::BatchMtpDraftResult{} : mtp();
        // Wave-135-C: a zero-sync draft step carries no synced n_emit on the host, so the engine owns this
        // merge (device pack kernel + post-Verify-sync replay, same budget rule). `suffix` stays RAW here;
        // the merged count comes back as BatchMtpVerifyResult::splice_k for the stats below.
        if (result.zero_sync) return result;
        // Reserve every fallback slot before spending any spare packed rows.
        for (int b = 0; b < B; ++b) budget -= skip ? 2 : result.draft_k[b];
        for (int b = 0; b < B; ++b) {
            const int old = skip ? 2 : result.draft_k[b];
            int& k = suffix.draft_k[b];
            k = std::min(k, old + (keep_shape ? 0 : std::max(0, budget)));
            // A one-token suffix is safe only when it preserves the exact M=1
            // shape.  In particular, old==1 and k==1 must not be discarded.
            const bool k1_ok = cfg.allow_k1 && keep_shape && k >= 1 &&
                               (old == 1 || k == old);
            if ((k < (k1_ok ? 1 : 2)) || (keep_shape && k != old) || budget < 0) {
                k = 0;
                continue;
            }
            budget += old - k;
            result.draft_k[b] = k;
            std::copy_n(suffix.draft_ids[b], k, result.draft_ids[b]);
        }
        return result;
    }
};
} // namespace b4_splice

namespace b4_studio_turbo {

enum class B4BatchStepMode : uint8_t {
    PureDecodeSampled = 0,
    PureDecodeAllGreedy = 1,
    BatchMtpSpeculative = 2,
};

struct B4SlotStepInput {
    int32_t slot_id = -1;
    bool greedy = false;
    bool has_penalties = false;
    bool has_non_ban_user_bias = false;
    bool nowait_active = false;
    float nowait_neg_strength = 0.0f;
    bool want_logprobs = false;
    bool early_exit_eligible = false;
    bool bmtp_live = false;
    bool has_forced_toks = false;
    bool has_deferred_out = false;
    int max_new_rem = 0;
    int suffix_len = 0;
    int slot_cap = 0;
    int think_rem = -1; // -1 = unlimited or outside [THINK]
    int32_t hard_bans[2] = {-1, -1};
    int num_hard_bans = 0;
    float temperature = 0.0f;
    float min_p = 0.0f;
    uint64_t rng_seed = 0;
};

struct B4HardBanSplit {
    bool ok = false;
    int32_t bans[2] = {-1, -1};
    int num_non_ban = 0;
    bool uniform_neg_non_ban = false;
    float neg_strength = 0.0f;
};

inline B4HardBanSplit split_hard_bans_and_nowait_bias(
    const int32_t* bias_ids,
    const float* bias_vals,
    int n_bias,
    bool has_penalties) noexcept
{
    B4HardBanSplit out{};
    if (has_penalties || n_bias < 0) return out;
    if (n_bias > 0 && (!bias_ids || !bias_vals)) return out;
    int nb = 0;
    bool have_neg = false;
    uint32_t neg_bits = 0u;
    for (int i = 0; i < n_bias; ++i) {
        const float v = bias_vals[i];
        if (!std::isfinite(v)) return out;
        if (v <= -1e29f) {
            if (nb >= 2) return out;
            out.bans[nb++] = bias_ids[i];
        } else if (v < 0.0f) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &v, sizeof(uint32_t));
            if (!have_neg) {
                out.neg_strength = v;
                neg_bits = bits;
                have_neg = true;
                out.uniform_neg_non_ban = true;
            } else if (bits != neg_bits) {
                out.uniform_neg_non_ban = false;
            }
            ++out.num_non_ban;
        } else {
            return out;
        }
    }
    if (out.bans[0] > out.bans[1]) std::swap(out.bans[0], out.bans[1]);
    out.ok = true;
    return out;
}

inline bool check_shared_hard_bans(
    const int32_t* const* slot_bias_ids,
    const float* const* slot_bias_vals,
    const int* slot_n_bias,
    int B,
    int32_t (&out_bans)[2]) noexcept
{
    out_bans[0] = out_bans[1] = -1;
    if (B <= 0 || !slot_bias_ids || !slot_bias_vals || !slot_n_bias) return false;
    for (int b = 0; b < B; ++b) {
        const auto sp = split_hard_bans_and_nowait_bias(
            slot_bias_ids[b], slot_bias_vals[b], slot_n_bias[b], /*has_penalties=*/false);
        if (!sp.ok || sp.num_non_ban != 0) return false;
        if (b == 0) {
            out_bans[0] = sp.bans[0];
            out_bans[1] = sp.bans[1];
        } else if (sp.bans[0] != out_bans[0] || sp.bans[1] != out_bans[1]) {
            return false;
        }
    }
    return true;
}

inline bool check_shared_nowait_bias(
    const B4SlotStepInput* slots, int B, float& out_neg_strength) noexcept
{
    out_neg_strength = 0.0f;
    if (!slots || B <= 0) return false;
    uint32_t bits0 = 0u;
    for (int b = 0; b < B; ++b) {
        if (!slots[b].nowait_active || slots[b].has_penalties ||
            slots[b].has_non_ban_user_bias ||
            !std::isfinite(slots[b].nowait_neg_strength) ||
            !(slots[b].nowait_neg_strength < 0.0f)) {
            return false;
        }
        uint32_t bi = 0u;
        std::memcpy(&bi, &slots[b].nowait_neg_strength, sizeof(uint32_t));
        if (b == 0) {
            out_neg_strength = slots[b].nowait_neg_strength;
            bits0 = bi;
        } else if (bi != bits0) {
            return false;
        }
    }
    return true;
}

struct B4BatchStepPlan {
    B4BatchStepMode mode = B4BatchStepMode::PureDecodeSampled;
    bool all_greedy = false;
    bool shared_bans_ok = false;
    int32_t ban_a = -1;
    int32_t ban_b = -1;
    bool shared_nowait_ok = false;
    float shared_nowait_neg = 0.0f;
    int slot_max_k[8] = {};
    int order[8] = {};
};

inline B4BatchStepPlan choose_b4_batch_step_mode(
    const B4SlotStepInput* slots, int B, int bmtp_max_k, bool turbo_enabled) noexcept
{
    B4BatchStepPlan plan{};
    if (!slots || B <= 0 || B > 8) return plan;
    for (int i = 0; i < B; ++i) plan.order[i] = i;
    if (turbo_enabled) {
        for (int i = 1; i < B; ++i) {
            const int ki = plan.order[i];
            const int32_t ks = slots[ki].slot_id;
            int j = i - 1;
            while (j >= 0 && slots[plan.order[j]].slot_id > ks) {
                plan.order[j + 1] = plan.order[j];
                --j;
            }
            plan.order[j + 1] = ki;
        }
    }
    if (!turbo_enabled) {
        plan.mode = B4BatchStepMode::PureDecodeSampled;
        return plan;
    }

    bool all_greedy = true;
    bool shared_bans_ok = true;
    bool any_pen = false;
    bool any_lp_or_ee = false;
    bool any_bmtp_live = false;
    bool any_deferred_out = false;
    int32_t b0[2] = {-1, -1};
    for (int i = 0; i < B; ++i) {
        const auto& s = slots[plan.order[i]];
        int32_t cb[2] = {-1, -1};
        if (s.num_hard_bans > 2) {
            shared_bans_ok = false;
        } else {
            for (int k = 0; k < s.num_hard_bans; ++k) cb[k] = s.hard_bans[k];
            if (cb[0] > cb[1]) std::swap(cb[0], cb[1]);
            if (i == 0) {
                b0[0] = cb[0];
                b0[1] = cb[1];
            } else if (cb[0] != b0[0] || cb[1] != b0[1]) {
                shared_bans_ok = false;
            }
        }
        if (s.has_penalties) any_pen = true;
        if (s.want_logprobs || s.early_exit_eligible) any_lp_or_ee = true;
        if (!s.greedy || s.has_penalties || s.has_non_ban_user_bias || s.nowait_active ||
            s.want_logprobs || s.early_exit_eligible) {
            all_greedy = false;
        }
        if (s.bmtp_live) any_bmtp_live = true;
        if (s.has_deferred_out) any_deferred_out = true;
    }
    plan.shared_bans_ok = shared_bans_ok;
    if (shared_bans_ok) {
        plan.ban_a = b0[0];
        plan.ban_b = b0[1];
    }
    plan.shared_nowait_ok = check_shared_nowait_bias(slots, B, plan.shared_nowait_neg);

    // Wave-108C: mixed-cohort per-slot Batch-MTP — non-persistent / live slots keep K>0 even when
    // sharing a B=4 batch with a persistent or non-BMTP slot (which safely runs dk=0).
    if (B >= 2 && bmtp_max_k > 0 && any_bmtp_live && !any_deferred_out && !any_pen && !any_lp_or_ee) {
        plan.mode = B4BatchStepMode::BatchMtpSpeculative;
        plan.all_greedy = all_greedy;
        for (int i = 0; i < B; ++i) {
            const auto& s = slots[plan.order[i]];
            int wk = (!s.bmtp_live || s.has_forced_toks) ? 0 : bmtp_max_k;
            if (wk > 0 && s.max_new_rem > 0) wk = std::min(wk, std::max(0, s.max_new_rem - 1));
            if (wk > 0 && s.think_rem >= 0) wk = std::min(wk, std::max(0, s.think_rem - 1));
            if (wk > 0 && s.slot_cap > 0) wk = std::min(wk, std::max(0, s.slot_cap - s.suffix_len - 2));
            plan.slot_max_k[i] = std::max(0, wk);
        }
        return plan;
    }
    if (all_greedy && shared_bans_ok) {
        plan.mode = B4BatchStepMode::PureDecodeAllGreedy;
        plan.all_greedy = true;
        return plan;
    }
    plan.mode = B4BatchStepMode::PureDecodeSampled;
    plan.all_greedy = false;
    return plan;
}

inline bool check_dice_slot_coupling(
    const B4SlotStepInput* slots, int B, bool& out_uniform_temp) noexcept
{
    out_uniform_temp = false;
    if (!slots || B <= 0) return false;
    bool have_sampled = false;
    float t0 = 0.0f;
    bool uniform = true;
    for (int i = 0; i < B; ++i) {
        if (slots[i].greedy || slots[i].temperature <= 1e-6f) {
            if (have_sampled) uniform = false;
            continue;
        }
        if (slots[i].rng_seed == 0ULL) return false;
        if (!have_sampled) {
            t0 = slots[i].temperature;
            have_sampled = true;
            if (i > 0) uniform = false;
        } else if (std::fabs(slots[i].temperature - t0) > 1e-6f) {
            uniform = false;
        }
    }
    out_uniform_temp = have_sampled && uniform;
    return have_sampled;
}

} // namespace b4_studio_turbo

// Wave-82 Track B2: Studio continuous-batch eligibility (empty == eligible).
// Lifts artificial exclusions on stream, tools, mixed prompts/lengths, nowait_bias,
// think_budget, think_early_exit, and RequestEffortPlan; keeps genuinely solo ops solo.
// Wave-86 T3: when allow_advisory_cache_breakpoints=true (NEFON_B4_STUDIO_TURBO=1),
// Anthropic/OpenAI ephemeral cache_control hints no longer force Studio agents solo.
inline const char* hetero_studio_reject_reason(const NemoChonkGenParams& params,
                                               size_t prompt_tokens,
                                               bool forced_tool,
                                               bool has_runtime_lora,
                                               bool has_decensor,
                                               bool clm_residual_active,
                                               bool decensor_batch_per_row_supported = false,
                                               bool allow_advisory_cache_breakpoints = false,
                                               bool batch_unlock_enabled = false,
                                               std::string_view req_lora_stack_id = {},
                                               bool cohort_lora_locked = false,
                                               std::string_view cohort_lora_stack_id = {},
                                               bool b4_persistent_batch = false,
                                               bool allow_shared_lora = false) noexcept {
    batch_unlock::BatchAdmissionPolicyInput in{};
    in.unlock_enabled                   = batch_unlock_enabled;
    in.prompt_tokens                    = prompt_tokens;
    in.max_tokens                       = params.max_tokens;
    in.has_media                        = params.has_media || (params.mm_overrides && !params.mm_overrides->empty());
    in.persistent_mode                  = params.persistent_mode || params.persistent_verify_passes > 0;
    in.has_grammar                      = params.response_format.active();
    in.forced_tool                      = forced_tool || !params.forced_after_think.empty();
    in.deepconf                         = params.deepconf || params.deepconf_prune;
    in.has_cache_breakpoints            = !params.cache_breakpoints.empty();
    in.allow_advisory_cache_breakpoints = allow_advisory_cache_breakpoints;
    in.has_runtime_lora                 = has_runtime_lora || !params.lora_adapter.empty();
    in.req_lora_stack_id                = req_lora_stack_id.empty()
        ? std::string_view(params.lora_adapter)
        : req_lora_stack_id;
    in.cohort_lora_locked               = cohort_lora_locked;
    in.cohort_lora_stack_id             = cohort_lora_stack_id;
    in.has_decensor                     = has_decensor;
    in.decensor_batch_per_row_supported = decensor_batch_per_row_supported;
    in.clm_residual_active              = clm_residual_active;
    in.b4_persistent_batch              = b4_persistent_batch;
    in.allow_shared_lora                = allow_shared_lora;
    return batch_unlock::evaluate_studio_unlock_admission(in);
}

template <typename Eng>
inline bool engine_batch_decensor_per_row_supported(const Eng& eng) noexcept {
    if constexpr (requires { eng.batch_decensor_per_row_supported(); }) {
        return static_cast<bool>(eng.batch_decensor_per_row_supported());
    }
    return false;
}

// Wave-82 Track B2 (ZAI P0 #5): precheck engine route capability BEFORE waiting in a
// coalesce window, eliminating the 20 ms wait -> exception -> B=1 fallback loop.
// When require_hetero_slot_prefill=true (HeteroStreamBatchRunner calling prefill_into_slot),
// non-slab engines MUST expose non_slab_batch_ready()==true (Track B1) or fail closed to solo.
template <typename Eng>
inline const char* engine_batch_route_reject_reason(const Eng& eng,
                                                    bool require_hetero_slot_prefill = false) noexcept {
    if (!eng.is_initialized()) return "engine_uninitialized";
    int max_slots = 1;
    if constexpr (requires { eng.max_batch_slots(); }) {
        max_slots = static_cast<int>(eng.max_batch_slots());
    }
    if (max_slots < 2) return "batch_disabled_or_b1";
    bool slab_mode = false;
    if constexpr (requires { eng.batch_slab_mode(); }) {
        slab_mode = static_cast<bool>(eng.batch_slab_mode());
    }
    if (slab_mode) {
        int cap = 0;
        if constexpr (requires { eng.slot_slab_cap(); }) {
            cap = static_cast<int>(eng.slot_slab_cap());
        }
        if (cap < 2) return "no_slot_capacity";
        return "";
    }
    bool non_slab_ready = false;
    if constexpr (requires { eng.non_slab_batch_ready(); }) {
        non_slab_ready = static_cast<bool>(eng.non_slab_batch_ready());
    }
    bool pageable_8m = false;
    if constexpr (requires { eng.longctx_pageable_8m_active(); }) {
        pageable_8m = static_cast<bool>(eng.longctx_pageable_8m_active());
    }
    if (pageable_8m) {
        if (!non_slab_ready) return "pageable_8m_no_nonslab_batch";
        return "";
    }
    if (require_hetero_slot_prefill && !non_slab_ready) {
        return "no_slab_mode_for_hetero";
    }
    return "";
}

// Wave-82 Track B1+B2 seam: resolve per-slot KV capacity for HeteroStreamBatchRunner.
// Uses slot_slab_cap() in slab mode, slot_hot_vram_cap() in W49A non-slab batch mode,
// and effective_max_ctx as fallback.
template <typename Eng>
inline int engine_hetero_slot_cap(const Eng& eng, int effective_max_ctx) noexcept {
    bool slab_mode = false;
    if constexpr (requires { eng.batch_slab_mode(); }) {
        slab_mode = static_cast<bool>(eng.batch_slab_mode());
    }
    if (slab_mode) {
        if constexpr (requires { eng.slot_slab_cap(); }) {
            return static_cast<int>(eng.slot_slab_cap());
        }
    }
    if constexpr (requires { eng.non_slab_batch_ready(); eng.slot_hot_vram_cap(); }) {
        if (eng.non_slab_batch_ready()) {
            if constexpr (requires { eng.batch_hugepage_and_unlock(); eng.batch_unlocked_slot_cap(); }) {
                if (eng.batch_hugepage_and_unlock() && eng.batch_unlocked_slot_cap() > 0) {
                    return std::min(effective_max_ctx, static_cast<int>(eng.batch_unlocked_slot_cap()));
                }
            }
            if (eng.slot_hot_vram_cap() > 0) {
                return static_cast<int>(eng.slot_hot_vram_cap());
            }
        }
    }
    return effective_max_ctx;
}

// Wave-81 Astra §8.3 + Wave-82 Track B2: single primary non-batching reason per request
// (empty == eligible). When hetero_studio_mode=false, preserves exact W81 legacy rules.
inline const char* batch_coalesce_reject_reason(const NemoChonkGenParams& params,
                                                size_t prompt_tokens,
                                                bool has_tools,
                                                bool forced_generation,
                                                bool is_stream,
                                                bool has_on_token,
                                                bool clm_residual_active,
                                                bool batch_logprobs_supported = false,
                                                bool hetero_studio_mode = false,
                                                bool decensor_batch_per_row_supported = false,
                                                bool allow_advisory_cache_breakpoints = false) noexcept {
    if (hetero_studio_mode) {
        (void)has_tools;
        (void)is_stream;
        (void)has_on_token;
        (void)batch_logprobs_supported;
        return hetero_studio_reject_reason(
            params, prompt_tokens, forced_generation,
            /*has_runtime_lora=*/false, /*has_decensor=*/false, clm_residual_active,
            decensor_batch_per_row_supported, allow_advisory_cache_breakpoints);
    }
    if (prompt_tokens == 0) return "empty_prompt";
    if (is_stream || has_on_token) return "stream";
    if (params.has_media || (params.mm_overrides && !params.mm_overrides->empty())) return "media";
    if (has_tools || forced_generation) return "tools";
    if (params.response_format.active()) return "response_format";
    if (params.persistent_mode || params.persistent_verify_passes > 0) return "persistent";
    if (params.return_logprobs && !batch_logprobs_supported) return "logprobs";
    if ((params.deepconf || params.deepconf_prune) && !batch_logprobs_supported) return "deepconf";
    if (!params.logit_bias.empty() || !params.forced_after_think.empty()) return "logit_bias_or_forced";
    if (!params.prefill_forced_prefix.empty() || !params.cache_breakpoints.empty()) return "forced_prefix_or_breakpoints";
    if (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f ||
        params.repetition_penalty != 1.0f) {
        return "penalties";
    }
    if (params.nowait_bias > 0.0f || params.think_close_ramp > 0.0f ||
        params.mtp_think_exit_prob > 0.0f || params.entropy_think_exit > 0.0f) {
        return "think_exit_or_nowait";
    }
    if (clm_residual_active) return "clm_residual";
    return "";
}

inline bool batch_coalesce_request_eligible(const NemoChonkGenParams& params,
                                            size_t prompt_tokens,
                                            bool has_tools,
                                            bool forced_generation,
                                            bool is_stream,
                                            bool has_on_token,
                                            bool clm_residual_active,
                                            bool batch_logprobs_supported = false,
                                            bool hetero_studio_mode = false) {
    return batch_coalesce_reject_reason(
               params, prompt_tokens, has_tools, forced_generation,
               is_stream, has_on_token, clm_residual_active,
               batch_logprobs_supported, hetero_studio_mode)[0] == '\0';
}

// Wave-82 Track B2: bounded exponential cooldown circuit breaker replacing permanent
// batch_coalesce_disabled_. Auto-probes (half-open) after cooldown and resets on success.
class BatchCircuitBreaker {
public:
    explicit BatchCircuitBreaker(uint64_t threshold = 3,
                                 uint64_t base_cooldown_ms = 5000,
                                 uint64_t max_cooldown_ms = 60000) noexcept
        : threshold_(std::max<uint64_t>(1, threshold)),
          base_cooldown_ms_(std::max<uint64_t>(1, base_cooldown_ms)),
          max_cooldown_ms_(std::max<uint64_t>(base_cooldown_ms_, max_cooldown_ms)) {}

    bool allow(uint64_t now_ms) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return cooldown_until_ms_ == 0 || now_ms >= cooldown_until_ms_;
    }

    // Returns true when this failure opened or extended a temporary cooldown (never permanent).
    bool record_failure(uint64_t now_ms) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        ++fail_streak_;
        ++transient_fallbacks_;
        if (fail_streak_ < threshold_) return false;
        const uint64_t shift = std::min<uint64_t>(fail_streak_ - threshold_, 4u);
        uint64_t cd = base_cooldown_ms_;
        for (uint64_t i = 0; i < shift; ++i) {
            if (cd >= max_cooldown_ms_ / 2u) {
                cd = max_cooldown_ms_;
                break;
            }
            cd *= 2u;
        }
        current_cooldown_ms_ = std::min(cd, max_cooldown_ms_);
        cooldown_until_ms_ = now_ms + current_cooldown_ms_;
        return true;
    }

    void record_success() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cooldown_until_ms_ != 0 || fail_streak_ >= threshold_) {
            ++recoveries_;
        }
        fail_streak_ = 0;
        current_cooldown_ms_ = 0;
        cooldown_until_ms_ = 0;
    }

    bool cooldown_active(uint64_t now_ms) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return cooldown_until_ms_ != 0 && now_ms < cooldown_until_ms_;
    }

    uint64_t cooldown_remaining_ms(uint64_t now_ms) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cooldown_until_ms_ == 0 || now_ms >= cooldown_until_ms_) return 0;
        return cooldown_until_ms_ - now_ms;
    }

    uint64_t fail_streak() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return fail_streak_;
    }
    uint64_t transient_fallbacks() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return transient_fallbacks_;
    }
    uint64_t recoveries() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return recoveries_;
    }

private:
    const uint64_t threshold_;
    const uint64_t base_cooldown_ms_;
    const uint64_t max_cooldown_ms_;
    mutable std::mutex mtx_;
    uint64_t fail_streak_ = 0;
    uint64_t transient_fallbacks_ = 0;
    uint64_t recoveries_ = 0;
    uint64_t current_cooldown_ms_ = 0;
    uint64_t cooldown_until_ms_ = 0;
};

// Wave-82 Track B2: thread-safe batch telemetry exposed via /api/stats and per-request timings.
class BatchTelemetryCounters {
public:
    void record_eligible() noexcept { eligible_requests_.fetch_add(1, std::memory_order_relaxed); }
    void record_batched(double avg_b, double coalesce_wait_ms) noexcept {
        batched_requests_.fetch_add(1, std::memory_order_relaxed);
        add_batch_size_sample(avg_b);
        add_coalesce_wait(coalesce_wait_ms);
        add_queue_wait(coalesce_wait_ms); // backward compat: total enqueue->admit wait
    }
    void record_batched(double avg_b, double queue_wait_ms, double coalesce_window_wait_ms) noexcept {
        batched_requests_.fetch_add(1, std::memory_order_relaxed);
        add_batch_size_sample(avg_b);
        add_coalesce_wait(queue_wait_ms); // backward compat alias
        add_queue_wait(queue_wait_ms);
        add_coalesce_window_wait(coalesce_window_wait_ms);
    }
    void record_solo(const std::string& reason, double coalesce_wait_ms = 0.0) {
        solo_requests_.fetch_add(1, std::memory_order_relaxed);
        add_batch_size_sample(1.0);
        add_coalesce_wait(coalesce_wait_ms);
        add_queue_wait(coalesce_wait_ms);
        if (!reason.empty() && reason != "none") {
            std::lock_guard<std::mutex> lk(reasons_mtx_);
            non_batch_reasons_[reason] += 1;
            last_non_batch_reason_ = reason;
        }
    }
    void record_solo(const std::string& reason, double queue_wait_ms, double coalesce_window_wait_ms) {
        solo_requests_.fetch_add(1, std::memory_order_relaxed);
        add_batch_size_sample(1.0);
        add_coalesce_wait(queue_wait_ms); // backward compat alias
        add_queue_wait(queue_wait_ms);
        add_coalesce_window_wait(coalesce_window_wait_ms);
        if (!reason.empty() && reason != "none") {
            std::lock_guard<std::mutex> lk(reasons_mtx_);
            non_batch_reasons_[reason] += 1;
            last_non_batch_reason_ = reason;
        }
    }
    void record_fallback() noexcept { fallback_count_.fetch_add(1, std::memory_order_relaxed); }
    void record_preemption() noexcept { preemptions_.fetch_add(1, std::memory_order_relaxed); }
    void record_batch_step(int B, double step_us) noexcept {
        if (B <= 0) return;
        total_batch_tokens_.fetch_add(static_cast<uint64_t>(B), std::memory_order_relaxed);
        if (step_us > 0.0) {
            total_batch_decode_us_.fetch_add(static_cast<uint64_t>(step_us), std::memory_order_relaxed);
        }
    }
    void set_active_slots(int slots) noexcept {
        active_slots_.store(std::max(0, slots), std::memory_order_relaxed);
    }
    void set_last_batch_mode(bool is_hetero, int peak_b) noexcept {
        last_mode_hetero_.store(is_hetero, std::memory_order_relaxed);
        last_peak_batch_.store(std::max(1, peak_b), std::memory_order_relaxed);
    }

    double batch_size_avg() const noexcept {
        const uint64_t n = batch_size_samples_.load(std::memory_order_relaxed);
        if (n == 0) return 1.0;
        return static_cast<double>(sum_batch_size_milli_.load(std::memory_order_relaxed)) /
               (static_cast<double>(n) * 1000.0);
    }

    double batch_agg_tok_s() const noexcept {
        const uint64_t us = total_batch_decode_us_.load(std::memory_order_relaxed);
        if (us == 0) return 0.0;
        return static_cast<double>(total_batch_tokens_.load(std::memory_order_relaxed)) /
               (static_cast<double>(us) / 1e6);
    }

    double coalesce_wait_ms_avg() const noexcept {
        const uint64_t n = coalesce_wait_samples_.load(std::memory_order_relaxed);
        if (n == 0) return 0.0;
        return (static_cast<double>(total_coalesce_wait_us_.load(std::memory_order_relaxed)) / 1000.0) /
               static_cast<double>(n);
    }

    // Wave-137-E: explicit queue wait (enqueue->admission/snapshot). Backward-compat alias of coalesce_wait_ms_avg.
    double queue_wait_ms_avg() const noexcept {
        const uint64_t n = queue_wait_samples_.load(std::memory_order_relaxed);
        if (n == 0) return 0.0;
        return (static_cast<double>(total_queue_wait_us_.load(std::memory_order_relaxed)) / 1000.0) /
               static_cast<double>(n);
    }

    // Wave-137-E: actual coalesce window sleep (0 when deadline already passed / no coalesce).
    double coalesce_window_wait_ms_avg() const noexcept {
        const uint64_t n = coalesce_window_wait_samples_.load(std::memory_order_relaxed);
        if (n == 0) return 0.0;
        return (static_cast<double>(total_coalesce_window_wait_us_.load(std::memory_order_relaxed)) / 1000.0) /
               static_cast<double>(n);
    }

    nlohmann::json to_json(bool enabled,
                           bool studio_enabled,
                           int max_slots,
                           const BatchCircuitBreaker& cb,
                           uint64_t now_ms) const {
        nlohmann::json reasons = nlohmann::json::object();
        std::string last_reason;
        {
            std::lock_guard<std::mutex> lk(reasons_mtx_);
            for (const auto& kv : non_batch_reasons_) {
                reasons[kv.first] = kv.second;
            }
            last_reason = last_non_batch_reason_;
        }
        const int cur_active = active_slots_.load(std::memory_order_relaxed);
        const int mode_b = (cur_active > 0) ? cur_active : last_peak_batch_.load(std::memory_order_relaxed);
        return {
            {"enabled", enabled},
            {"studio_batch_enabled", studio_enabled},
            {"mode", format_batch_mode(last_mode_hetero_.load(std::memory_order_relaxed), mode_b)},
            {"active_slots", cur_active},
            {"max_slots", max_slots},
            {"eligible_requests", eligible_requests_.load(std::memory_order_relaxed)},
            {"batched_requests", batched_requests_.load(std::memory_order_relaxed)},
            {"solo_requests", solo_requests_.load(std::memory_order_relaxed)},
            {"batch_size_avg", batch_size_avg()},
            {"batch_agg_tok_s", batch_agg_tok_s()},
            {"coalesce_wait_ms_avg", coalesce_wait_ms_avg()},
            {"queue_wait_ms_avg", queue_wait_ms_avg()},
            {"coalesce_window_wait_ms_avg", coalesce_window_wait_ms_avg()},
            {"fallback_count", fallback_count_.load(std::memory_order_relaxed)},
            {"preemptions", preemptions_.load(std::memory_order_relaxed)},
            {"cooldown_active", cb.cooldown_active(now_ms)},
            {"fail_streak", cb.fail_streak()},
            {"cooldown_remaining_ms", cb.cooldown_remaining_ms(now_ms)},
            {"recoveries", cb.recoveries()},
            {"non_batch_reasons", std::move(reasons)},
            {"last_non_batch_reason", last_reason.empty() ? "none" : last_reason}
        };
    }

private:
    void add_batch_size_sample(double b) noexcept {
        const uint64_t milli = static_cast<uint64_t>(std::max(1000.0, b * 1000.0));
        sum_batch_size_milli_.fetch_add(milli, std::memory_order_relaxed);
        batch_size_samples_.fetch_add(1, std::memory_order_relaxed);
    }
    void add_coalesce_wait(double ms) noexcept {
        if (ms < 0.0) ms = 0.0;
        total_coalesce_wait_us_.fetch_add(static_cast<uint64_t>(ms * 1000.0), std::memory_order_relaxed);
        coalesce_wait_samples_.fetch_add(1, std::memory_order_relaxed);
    }
    void add_queue_wait(double ms) noexcept {
        if (ms < 0.0) ms = 0.0;
        total_queue_wait_us_.fetch_add(static_cast<uint64_t>(ms * 1000.0), std::memory_order_relaxed);
        queue_wait_samples_.fetch_add(1, std::memory_order_relaxed);
    }
    void add_coalesce_window_wait(double ms) noexcept {
        if (ms < 0.0) ms = 0.0;
        total_coalesce_window_wait_us_.fetch_add(static_cast<uint64_t>(ms * 1000.0), std::memory_order_relaxed);
        coalesce_window_wait_samples_.fetch_add(1, std::memory_order_relaxed);
    }

    std::atomic<uint64_t> eligible_requests_{0};
    std::atomic<uint64_t> batched_requests_{0};
    std::atomic<uint64_t> solo_requests_{0};
    std::atomic<uint64_t> fallback_count_{0};
    std::atomic<uint64_t> preemptions_{0};
    std::atomic<uint64_t> sum_batch_size_milli_{0};
    std::atomic<uint64_t> batch_size_samples_{0};
    std::atomic<uint64_t> total_batch_tokens_{0};
    std::atomic<uint64_t> total_batch_decode_us_{0};
    std::atomic<uint64_t> total_coalesce_wait_us_{0};
    std::atomic<uint64_t> coalesce_wait_samples_{0};
    // Wave-137-E: separated queue wait vs true coalesce window wait.
    std::atomic<uint64_t> total_queue_wait_us_{0};
    std::atomic<uint64_t> queue_wait_samples_{0};
    std::atomic<uint64_t> total_coalesce_window_wait_us_{0};
    std::atomic<uint64_t> coalesce_window_wait_samples_{0};
    std::atomic<int> active_slots_{0};
    std::atomic<bool> last_mode_hetero_{false};
    std::atomic<int> last_peak_batch_{1};
    mutable std::mutex reasons_mtx_;
    std::unordered_map<std::string, uint64_t> non_batch_reasons_;
    std::string last_non_batch_reason_;
};

// Safe numerically stable top-1 probability helper for per-slot entropy early exit.
inline float compute_top1_prob_from_logits(const float* logits, int vocab_size) noexcept {
    if (!logits || vocab_size <= 0) return -1.0f;
    float max_l = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    if (!std::isfinite(max_l)) return -1.0f;
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        sum += std::exp(static_cast<double>(logits[i] - max_l));
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return -1.0f;
    return static_cast<float>(1.0 / sum);
}

// ============================================================================
// Wave-48B: True Heterogeneous Continuous Batching (opt-in, default 0)
//   - SlotMailbox: per-slot bounded SPSC-ish token/logprob mailbox. Producer
//     (BatchRunner) never blocks on a slow SSE client; a full mailbox pauses
//     only that slot via backpressure until the consumer drains below its
//     resume watermark. Client abort/disconnect wakes the consumer and asks
//     the runner to free just that slot.
//   - HeteroBatchScheduler: pure CPU SRPT chunk + slot lifecycle policy. It is
//     independently unit-testable and drives the runner's admission order.
// ============================================================================
inline bool parse_hetero_batch_runner_env(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : hf::env::get("NEFON_HETERO_BATCH_RUNNER");
    if (!v || !v[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

struct HeteroTokenEvent {
    int64_t token_id = -1;
    uint64_t seq = 0;
    // Compact log-prob data built without tokenizer detokenization strings; the
    // request thread localizes token text/bytes before exposing it to callers.
    std::shared_ptr<const TokenLogprobEntry> logprob;
};

struct HeteroFinishInfo {
    bool retry_solo = false;
    std::string retry_solo_reason;
    std::string finish_reason = "stop";
    std::string matched_stop_sequence;
    std::string error;
    bool aborted = false;
    bool preempted = false;
    bool console_aborted = false;
    double queue_ms = 0.0;
    double coalesce_wait_ms = 0.0;        // total enqueue->admission wait (backward compat)
    double coalesce_window_wait_ms = 0.0;  // actual coalesce window sleep (W137-E)
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int batch_size = 1;
    double batch_size_avg = 1.0;
    double batch_agg_tok_s = 0.0;
    std::string batch_mode = "solo";
    std::string non_batch_reason;
    int think_tokens = 0;
    bool think_forced = false;
    uint64_t batch_steps = 0;
    uint64_t spec_steps = 0;
    uint64_t spec_verified = 0;
    uint64_t spec_accepted = 0;
    size_t batch_shared_prefix_len = 0;
    size_t prefix_hit = 0;
    uint64_t final_rng = 0;
    bool has_final_rng = false;
    int persistent_verify_passes_used = 0;
    uint64_t persistent_cues_requested = 0;
    uint64_t persistent_cues_started = 0;
    uint64_t persistent_cues_completed = 0;
    uint64_t persistent_cues_interrupted = 0;
    uint64_t persistent_tool_peek_bypasses = 0;
    std::string persistent_stop_reason;
};

class SlotMailbox {
public:
    std::atomic<size_t> cached_tokens{0};
    enum class WaitStatus : uint8_t {
        Event = 0,
        Finished = 1,
        Aborted = 2,
        Timeout = 3,
    };

    explicit SlotMailbox(size_t capacity = 64, size_t resume_watermark = 16)
        : capacity_(std::max<size_t>(1, capacity)),
          resume_watermark_(std::min(resume_watermark, std::max<size_t>(1, capacity) - 1)) {}

    SlotMailbox(const SlotMailbox&) = delete;
    SlotMailbox& operator=(const SlotMailbox&) = delete;

    // Lifetime-safe wake hook so draining a backpressured mailbox wakes the batch runner
    // immediately on the (> resume_watermark -> <= resume_watermark) edge instead of waiting
    // out a blind 2 ms sleep, with zero UAF even if a consumer outlives the runner.
    struct ResumeWakeHook {
        std::unique_ptr<w124_idle::ProgressWake> progress;
        std::mutex mu;
        std::condition_variable* cv = nullptr;
        void notify() noexcept {
            if (progress) progress->notify();
            std::lock_guard<std::mutex> lk(mu);
            if (cv) cv->notify_all();
        }
        void detach() noexcept {
            std::lock_guard<std::mutex> lk(mu);
            cv = nullptr;
        }
    };

    void set_resume_wake(std::shared_ptr<ResumeWakeHook> hook) {
        std::lock_guard<std::mutex> lk(mtx_);
        resume_wake_ = std::move(hook);
    }

    // Non-blocking producer push. Returns false when the queue is full (caller
    // must defer the token and pause the slot), or when the mailbox is closed,
    // aborted, or a consumer-requested stop is pending.
    bool try_push(int64_t token_id, std::shared_ptr<const TokenLogprobEntry> logprob = {}) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (q_.size() >= capacity_ || closed_.load(std::memory_order_acquire) ||
                abort_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire)) {
                return false;
            }
            HeteroTokenEvent ev;
            ev.token_id = token_id;
            ev.seq = next_seq_++;
            ev.logprob = std::move(logprob);
            q_.push_back(std::move(ev));
            ++pushed_;
        }
        cv_.notify_all();
        return true;
    }

    bool try_pop(HeteroTokenEvent& out) {
        std::shared_ptr<ResumeWakeHook> wake;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (q_.empty()) return false;
            const size_t prev = q_.size();
            out = std::move(q_.front());
            q_.pop_front();
            if (prev > resume_watermark_ && q_.size() <= resume_watermark_) {
                wake = resume_wake_;
            }
        }
        if (wake) wake->notify();
        return true;
    }

    WaitStatus wait_pop_for(HeteroTokenEvent& out, std::chrono::milliseconds timeout) {
        std::shared_ptr<ResumeWakeHook> wake;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            auto take_front = [&]() {
                const size_t prev = q_.size();
                out = std::move(q_.front());
                q_.pop_front();
                if (prev > resume_watermark_ && q_.size() <= resume_watermark_) {
                    wake = resume_wake_;
                }
            };
            if (abort_.load(std::memory_order_acquire)) return WaitStatus::Aborted;
            if (!q_.empty()) {
                take_front();
            } else if (closed_.load(std::memory_order_acquire)) {
                return WaitStatus::Finished;
            } else {
                cv_.wait_for(lk, timeout, [&]() {
                    return !q_.empty() || abort_.load(std::memory_order_acquire) ||
                           closed_.load(std::memory_order_acquire);
                });
                if (abort_.load(std::memory_order_acquire)) return WaitStatus::Aborted;
                if (!q_.empty()) {
                    take_front();
                } else if (closed_.load(std::memory_order_acquire)) {
                    return WaitStatus::Finished;
                } else {
                    return WaitStatus::Timeout;
                }
            }
        }
        if (wake) wake->notify();
        return WaitStatus::Event;
    }

    // Consumer-side client disconnect / callback failure: drop this slot only.
    // The flag is stored while holding mtx_ so a consumer that has already
    // evaluated the wait predicate cannot miss the wake-up.
    void request_abort() {
        std::shared_ptr<ResumeWakeHook> wake;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            abort_.store(true, std::memory_order_release);
            wake = resume_wake_;
        }
        cv_.notify_all();
        if (wake) wake->notify();
    }

    // Consumer-side early stop (stop sequence / loop guard / tool flood): ask
    // the runner to finalize this slot without marking it as a client abort.
    void request_stop() {
        std::shared_ptr<ResumeWakeHook> wake;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_release);
            wake = resume_wake_;
        }
        cv_.notify_all();
        if (wake) wake->notify();
    }

    bool abort_requested() const noexcept { return abort_.load(std::memory_order_acquire); }
    bool stop_requested() const noexcept { return stop_.load(std::memory_order_acquire); }
    bool finished() const noexcept { return closed_.load(std::memory_order_acquire); }

    // Consumer-side request to close [THINK] on this slot only without aborting sibling slots.
    void request_force_close_think() noexcept {
        force_close_think_.store(true, std::memory_order_release);
    }
    bool consume_force_close_think() noexcept {
        return force_close_think_.exchange(false, std::memory_order_acq_rel);
    }

    // Producer terminal transition: queued token events remain drainable in
    // FIFO order before WaitStatus::Finished is reported.
    void set_finished(HeteroFinishInfo info) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (closed_.load(std::memory_order_acquire)) return;
            finish_ = std::move(info);
            closed_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    HeteroFinishInfo finish_info() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return finish_;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return q_.size();
    }
    size_t capacity() const noexcept { return capacity_; }
    size_t resume_watermark() const noexcept { return resume_watermark_; }
    bool full() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return q_.size() >= capacity_;
    }
    bool can_resume() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return q_.size() <= resume_watermark_;
    }
    uint64_t pushed() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return pushed_;
    }

private:
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<HeteroTokenEvent> q_;
    size_t capacity_ = 64;
    size_t resume_watermark_ = 16;
    uint64_t next_seq_ = 1;
    uint64_t pushed_ = 0;
    std::atomic<bool> closed_{false};
    std::atomic<bool> abort_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> force_close_think_{false};
    std::shared_ptr<ResumeWakeHook> resume_wake_;
    HeteroFinishInfo finish_{};
};

class HeteroBatchScheduler {
public:
    static constexpr int kMaxSlots = 8;

    enum class Phase : uint8_t {
        Free = 0,
        Prefilling = 1,
        Decoding = 2,
        Paused = 3, // Decoding slot paused by mailbox backpressure; KV/state untouched.
    };

    struct Options {
        int max_slots = kMaxSlots;
        int prefill_chunk_tokens = 1024; // C_pf, clamped [1, 65536]
        int srpt_aging_ms = 2000;        // 0 = no aging promotion (pure priority+SRPT)
    };

    struct PendingJob {
        uint64_t rid = 0;
        int prompt_tokens = 0;
        RequestPriority priority = RequestPriority::Normal;
        uint64_t seq = 0;
        std::chrono::steady_clock::time_point enqueued_at{};
        std::string session_key;
    };

    struct SlotState {
        Phase phase = Phase::Free;
        uint64_t rid = 0;
        int prompt_tokens = 0;
        int prefilled = 0;
        RequestPriority priority = RequestPriority::Normal;
        uint64_t seq = 0;
        std::string session_key;
    };

    struct Chunk {
        int slot = -1;
        uint64_t rid = 0;
        int start = 0;
        int count = 0;
        int remaining = 0;
    };

    HeteroBatchScheduler() : HeteroBatchScheduler(Options{}) {}
    explicit HeteroBatchScheduler(const Options& opt) {
        opt_.max_slots = std::clamp(opt.max_slots, 1, kMaxSlots);
        opt_.prefill_chunk_tokens = std::clamp(opt.prefill_chunk_tokens, 1, 65536);
        opt_.srpt_aging_ms = std::max(0, opt.srpt_aging_ms);
        reset();
    }

    const Options& options() const noexcept { return opt_; }

    void reset() {
        for (auto& s : slots_) s = SlotState{};
        pending_.clear();
        next_seq_ = 0;
    }

    uint64_t enqueue(uint64_t rid, int prompt_tokens, RequestPriority priority,
                     std::chrono::steady_clock::time_point now,
                     std::string session_key = {}) {
        PendingJob p;
        p.rid = rid;
        p.prompt_tokens = std::max(0, prompt_tokens);
        p.priority = priority;
        p.seq = ++next_seq_;
        p.enqueued_at = now;
        p.session_key = std::move(session_key);
        pending_.push_back(std::move(p));
        return pending_.back().seq;
    }

    int pending_count() const noexcept { return static_cast<int>(pending_.size()); }

    int free_slot_count() const noexcept {
        int n = 0;
        for (int i = 0; i < opt_.max_slots; ++i) {
            if (slots_[static_cast<size_t>(i)].phase == Phase::Free) ++n;
        }
        return n;
    }

    // Admit one pending job into the lowest free physical slot. Selection:
    //  1) aged waiters first (oldest seq) to prevent starvation,
    //  2) otherwise highest priority, then shortest prompt (SRPT), then oldest.
    // Returns the slot id, or -1 when no slot/job is available.
    int admit_next(std::chrono::steady_clock::time_point now) {
        int free_slot = -1;
        for (int i = 0; i < opt_.max_slots; ++i) {
            if (slots_[static_cast<size_t>(i)].phase == Phase::Free) {
                free_slot = i;
                break;
            }
        }
        if (free_slot < 0 || pending_.empty()) return -1;

        auto is_aged = [&](const PendingJob& p) {
            if (opt_.srpt_aging_ms <= 0) return false;
            return now - p.enqueued_at >= std::chrono::milliseconds(opt_.srpt_aging_ms);
        };
        auto active_for_session = [&](const std::string& sk) -> int {
            if (sk.empty()) return 0;
            int cnt = 0;
            for (int i = 0; i < opt_.max_slots; ++i) {
                const SlotState& st = slots_[static_cast<size_t>(i)];
                if (st.phase != Phase::Free && st.session_key == sk) ++cnt;
            }
            return cnt;
        };
        size_t best = 0;
        bool best_aged = is_aged(pending_[0]);
        for (size_t i = 1; i < pending_.size(); ++i) {
            const PendingJob& p = pending_[i];
            const PendingJob& b = pending_[best];
            const bool aged = is_aged(p);
            bool better = false;
            if (aged != best_aged) {
                better = aged;
            } else if (aged) {
                better = p.seq < b.seq; // FIFO among overdue waiters
            } else if (p.priority != b.priority) {
                better = static_cast<int>(p.priority) < static_cast<int>(b.priority);
            } else if (!p.session_key.empty() && !b.session_key.empty() &&
                       p.session_key != b.session_key &&
                       active_for_session(p.session_key) != active_for_session(b.session_key)) {
                // X-MegaSlot-Session fairness: prefer the session with fewer active slots.
                better = active_for_session(p.session_key) < active_for_session(b.session_key);
            } else if (p.prompt_tokens != b.prompt_tokens) {
                better = p.prompt_tokens < b.prompt_tokens;
            } else {
                better = p.seq < b.seq;
            }
            if (better) {
                best = i;
                best_aged = aged;
            }
        }

        const PendingJob job = std::move(pending_[best]);
        pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(best));
        SlotState& s = slots_[static_cast<size_t>(free_slot)];
        s = SlotState{};
        s.phase = Phase::Prefilling;
        s.rid = job.rid;
        s.prompt_tokens = job.prompt_tokens;
        s.prefilled = 0;
        s.priority = job.priority;
        s.seq = job.seq;
        s.session_key = job.session_key;
        return free_slot;
    }

    // SRPT prefill choice: smallest remaining prompt first (then priority, seq).
    int next_prefill_slot() const noexcept {
        int best = -1;
        for (int i = 0; i < opt_.max_slots; ++i) {
            const SlotState& s = slots_[static_cast<size_t>(i)];
            if (s.phase != Phase::Prefilling) continue;
            const int rem = remaining_prefill(i);
            if (rem <= 0) continue;
            if (best < 0) {
                best = i;
                continue;
            }
            const SlotState& b = slots_[static_cast<size_t>(best)];
            const int brem = remaining_prefill(best);
            const bool better =
                (rem != brem) ? (rem < brem)
                              : ((s.priority != b.priority)
                                     ? (static_cast<int>(s.priority) < static_cast<int>(b.priority))
                                     : (s.seq < b.seq));
            if (better) best = i;
        }
        return best;
    }

    // Take one C_pf-sized chunk from a slot's remaining prompt; 0-count when done.
    Chunk take_next_prefill_chunk(int slot) {
        Chunk out;
        if (slot < 0 || slot >= opt_.max_slots) return out;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        out.slot = slot;
        out.rid = s.rid;
        if (s.phase != Phase::Prefilling) return out;
        const int rem = remaining_prefill(slot);
        out.start = s.prefilled;
        out.count = std::min(opt_.prefill_chunk_tokens, rem);
        out.remaining = rem - out.count;
        s.prefilled += out.count;
        return out;
    }

    // Atomic-engine helper: mark all prompt tokens as prefetched/covered without
    // walking the chunk API (used when the engine prefill is all-or-nothing).
    void complete_prefill(int slot) {
        if (slot < 0 || slot >= opt_.max_slots) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.phase == Phase::Prefilling) s.prefilled = s.prompt_tokens;
    }

    bool prefill_complete(int slot) const noexcept {
        if (slot < 0 || slot >= opt_.max_slots) return false;
        const SlotState& s = slots_[static_cast<size_t>(slot)];
        return s.phase != Phase::Prefilling || s.prefilled >= s.prompt_tokens;
    }

    void mark_decoding(int slot) noexcept {
        if (slot < 0 || slot >= opt_.max_slots) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.phase == Phase::Prefilling && s.prefilled >= s.prompt_tokens) {
            s.phase = Phase::Decoding;
        }
    }

    void pause_slot(int slot) noexcept {
        if (slot < 0 || slot >= opt_.max_slots) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.phase == Phase::Decoding) s.phase = Phase::Paused;
    }

    void resume_slot(int slot) noexcept {
        if (slot < 0 || slot >= opt_.max_slots) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.phase == Phase::Paused) s.phase = Phase::Decoding;
    }

    void finish_slot(int slot) noexcept {
        if (slot < 0 || slot >= opt_.max_slots) return;
        slots_[static_cast<size_t>(slot)] = SlotState{};
    }

    std::vector<int> decoding_slots() const {
        std::vector<int> out;
        out.reserve(static_cast<size_t>(opt_.max_slots));
        for (int i = 0; i < opt_.max_slots; ++i) {
            if (slots_[static_cast<size_t>(i)].phase == Phase::Decoding) out.push_back(i);
        }
        return out;
    }

    int remaining_prefill(int slot) const noexcept {
        const SlotState* s = slot_state(slot);
        return s ? std::max(0, s->prompt_tokens - s->prefilled) : 0;
    }

    int occupied_slots() const noexcept {
        int n = 0;
        for (int i = 0; i < opt_.max_slots; ++i) {
            if (slots_[static_cast<size_t>(i)].phase != Phase::Free) ++n;
        }
        return n;
    }

    Phase slot_phase(int slot) const noexcept {
        const SlotState* s = slot_state(slot);
        return s ? s->phase : Phase::Free;
    }
    uint64_t slot_rid(int slot) const noexcept {
        const SlotState* s = slot_state(slot);
        return s ? s->rid : 0;
    }
    int slot_prompt_tokens(int slot) const noexcept {
        const SlotState* s = slot_state(slot);
        return s ? s->prompt_tokens : 0;
    }
    int slot_prefilled(int slot) const noexcept {
        const SlotState* s = slot_state(slot);
        return s ? s->prefilled : 0;
    }
    RequestPriority slot_priority(int slot) const noexcept {
        const SlotState* s = slot_state(slot);
        return s ? s->priority : RequestPriority::Background;
    }
    const std::string& slot_session_key(int slot) const noexcept {
        static const std::string kEmpty;
        const SlotState* s = slot_state(slot);
        return s ? s->session_key : kEmpty;
    }
    // Highest priority among waiting pending jobs (Background when empty).
    RequestPriority highest_pending_priority() const noexcept {
        RequestPriority best = RequestPriority::Background;
        for (const auto& p : pending_) {
            if (static_cast<int>(p.priority) < static_cast<int>(best)) best = p.priority;
        }
        return best;
    }
    // Returns the lowest-priority occupied slot strictly lower than incoming_prio (newest first),
    // or -1 if none can be preempted.
    int find_preemptable_slot(RequestPriority incoming_prio) const noexcept {
        int victim = -1;
        for (int i = 0; i < opt_.max_slots; ++i) {
            const SlotState& s = slots_[static_cast<size_t>(i)];
            if (s.phase == Phase::Free) continue;
            if (static_cast<int>(s.priority) <= static_cast<int>(incoming_prio)) continue;
            if (victim < 0) {
                victim = i;
                continue;
            }
            const SlotState& v = slots_[static_cast<size_t>(victim)];
            if (static_cast<int>(s.priority) > static_cast<int>(v.priority) ||
                (s.priority == v.priority && s.seq > v.seq)) {
                victim = i;
            }
        }
        return victim;
    }
    const std::array<SlotState, kMaxSlots>& slots() const noexcept { return slots_; }
    const std::vector<PendingJob>& pending_jobs() const noexcept { return pending_; }

private:
    // Guarded lookup shared by the read-only accessors: nullptr for any slot
    // index outside [0, max_slots), so callers never subscript the table.
    const SlotState* slot_state(int slot) const noexcept {
        return (slot >= 0 && slot < opt_.max_slots)
                   ? slots_.data() + static_cast<std::ptrdiff_t>(slot)
                   : nullptr;
    }

    Options opt_{};
    std::array<SlotState, kMaxSlots> slots_{};
    std::vector<PendingJob> pending_;
    uint64_t next_seq_ = 0;
};

struct BatchCoalesceJob {
    uint64_t rid = 0;
    const std::vector<int64_t>* prompt_ids = nullptr;
    NemoChonkGenParams params;
    uint64_t* rng_state = nullptr;
    std::function<bool()> cancel_check;
    uint64_t live_turn_seq = 0;
    std::shared_ptr<const RuntimeConfig> rc;
    std::string client_name;
    bool is_anthropic = false;
    std::chrono::steady_clock::time_point join_tp{};
    NemoChonkGenResult result;
    std::string error;
    bool done = false;
};

inline uint32_t cohort_srpt_work_hint(const std::vector<BatchCoalesceJob*>& members) noexcept {
    const BatchCoalesceJob* lead = members.empty() ? nullptr : members.front();
    const auto* lead_ids = lead ? lead->prompt_ids : nullptr;
    return static_cast<uint32_t>(
        std::min<size_t>(lead_ids ? lead_ids->size() : 0u, 0xFFFFFFFFu));
}

// Single-mutex rendezvous registry. The leader never holds `mtx_` while acquiring the turn gate
// or touching the engine, so there is no lock-order edge to the rest of the server.
class BatchCohortRegistry {
public:
    struct Cohort {
        uint64_t key = 0;
        const std::vector<int64_t>* anchor_prompt = nullptr;
        std::vector<BatchCoalesceJob*> members;
        std::chrono::steady_clock::time_point deadline{};
        std::chrono::steady_clock::time_point close_tp{};
        bool closed = false;
    };

    std::shared_ptr<Cohort> join(uint64_t key,
                                 const std::vector<int64_t>& prompt,
                                 BatchCoalesceJob* job,
                                 int max_slots,
                                 int coalesce_ms,
                                 bool& out_is_leader) {
        std::lock_guard<std::mutex> lk(mtx_);
        const auto now = std::chrono::steady_clock::now();
        auto it = cohorts_.find(key);
        if (it != cohorts_.end()) {
            const std::shared_ptr<Cohort>& c = it->second;
            if (c && !c->closed && now < c->deadline &&
                static_cast<int>(c->members.size()) < max_slots &&
                c->anchor_prompt && *c->anchor_prompt == prompt) {
                c->members.push_back(job);
                out_is_leader = false;
                cv_.notify_all();
                return c;
            }
        }
        auto c = std::make_shared<Cohort>();
        c->key = key;
        c->anchor_prompt = &prompt;
        c->members.push_back(job);
        c->deadline = now + std::chrono::milliseconds(std::max(1, coalesce_ms));
        cohorts_[key] = c;
        out_is_leader = true;
        return c;
    }

    bool leave_if_open(const std::shared_ptr<Cohort>& c, BatchCoalesceJob* job) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!c || c->closed) return false;
        auto& m = c->members;
        auto it = std::find(m.begin(), m.end(), job);
        if (it != m.end()) m.erase(it);
        if (m.empty()) cohorts_.erase(c->key);
        cv_.notify_all();
        return true;
    }

    std::vector<BatchCoalesceJob*> wait_and_close(const std::shared_ptr<Cohort>& c,
                                                  int max_slots,
                                                  const std::function<bool()>& leader_cancel,
                                                  const std::atomic<bool>& stop_flag) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait_until(lk, c->deadline, [&] {
            return c->closed ||
                   static_cast<int>(c->members.size()) >= max_slots ||
                   stop_flag.load(std::memory_order_acquire) ||
                   (leader_cancel && leader_cancel());
        });
        c->closed = true;
        c->close_tp = std::chrono::steady_clock::now();
        auto it = cohorts_.find(c->key);
        if (it != cohorts_.end() && it->second == c) cohorts_.erase(it);
        cv_.notify_all();
        return c->members;
    }

    // true: `job.done` is set and `job.result` / `job.error` may be read.
    // false: the job left its still-open cohort (cancelled / server stop) and must run standalone.
    bool wait_peer(const std::shared_ptr<Cohort>& c,
                   BatchCoalesceJob& job,
                   const std::function<bool()>& cancel_check,
                   const std::atomic<bool>& stop_flag) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&] {
            return job.done ||
                   (!c->closed &&
                    (stop_flag.load(std::memory_order_acquire) || (cancel_check && cancel_check())));
        });
        if (!job.done && c->closed) {
            cv_.wait(lk, [&] { return job.done; });
        }
        if (job.done) return true;
        auto& m = c->members;
        auto it = std::find(m.begin(), m.end(), &job);
        if (it != m.end()) m.erase(it);
        if (m.empty()) cohorts_.erase(c->key);
        cv_.notify_all();
        return false;
    }

    void complete(const std::shared_ptr<Cohort>& c, const char* incomplete_error) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (c) {
            for (BatchCoalesceJob* j : c->members) {
                if (!j->done) {
                    if (j->error.empty() && incomplete_error) j->error = incomplete_error;
                    j->done = true;
                }
            }
        }
        cv_.notify_all();
    }

    void notify_all() {
        std::lock_guard<std::mutex> lk(mtx_);
        cv_.notify_all();
    }

    size_t open_cohorts() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return cohorts_.size();
    }

private:
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::unordered_map<uint64_t, std::shared_ptr<Cohort>> cohorts_;
};

// W19-R4 (2d) + Wave-82 Track B2: scheduler / batch provenance fields shared by every `timings` JSON object.
inline void append_batch_timing_json(nlohmann::json& timings, const NemoChonkGenResult& res) {
    timings["queue_ms"] = res.queue_ms;
    timings["park_ms"] = res.park_ms;
    timings["coalesce_wait_ms"] = res.coalesce_wait_ms;
    timings["queue_wait_ms"] = res.coalesce_wait_ms; // W137-E: explicit total queue wait (backward compat alias)
    timings["coalesce_window_wait_ms"] = res.coalesce_window_wait_ms;
    timings["batch_size"] = res.batch_size;
    timings["batch_size_avg"] = res.batch_size_avg;
    timings["batch_steps"] = res.batch_steps;
    timings["batch_agg_tok_s"] = res.batch_agg_tok_s;
    timings["batch_mode"] = res.batch_mode.empty() ? "solo" : res.batch_mode;
    timings["batch_shared_prefix_len"] = res.batch_shared_prefix_len;
    timings["non_batch_reason"] = res.non_batch_reason.empty() ? "none" : res.non_batch_reason;
}

// ============================================================================
// Wave-82 Track B2: Mockable continuous heterogeneous streaming batch runner.
// Templated over `Backend` so Track B1's W49A multi-slot engine plugs straight
// in AND CPU ASan/UBSan tests drive real 4-slot concurrent streaming agents
// with zero GPU dependency.
// ============================================================================
template <typename Backend>
class HeteroStreamBatchRunner {
public:
    // Wave-143-A (default OFF): the server OWNS the drafter (it is the only place that has the
    // decoded vocabulary); the runner only observes a non-owning pointer. Null = flag off, and
    // every hook is a single pointer test, so the default path is free.
    void set_vcache_drafter(w143a::VCacheGrammarDrafter* d) noexcept { vcache_drafter_ = d; }
    // WAVE-145-B (default OFF): the server OWNS the CCD0 RCU repo-trie bridge; the runner only
    // observes a non-owning pointer. Null = flag off (single pointer test on every hook).
    void set_rcu_repo_trie(w144e::RcuRepoTrieBridge* b) noexcept { rcu_repo_trie_ = b; }

    struct Options {
        bool b4_allow_shared_lora = false; // W108-E (P0-3): shared-LoRA B=4 without HugePage unlock
        int max_slots = 4;
        int slot_cap = 0;
        int prefill_chunk_tokens = 1024;
        int mailbox_capacity = 64;
        int mailbox_resume_watermark = 16;
        bool studio_mode = false;
        bool b4_studio_turbo = false; // Wave-86 T3: canonical slot order, all_greedy, Batch-MTP
        bool prefill_superbatch = false;
        int interleave_tokens = 0;
        bool interleave_adaptive = false;
        bool batch_shared_cow_prefix = false; // Wave-97 T4: B=2..4 Shared CoW Prefix Tree
        bool batch_cow_interleave_fsm = false; // WAVE-145-B: guarded CoW-under-interleave FSM (needs batch_shared_cow_prefix)
        bool batch_hugepage_and_unlock = false; // Wave-99: shared-LoRA, per-slot grammar, spill guard
        bool b4_persistent_batch = false; // Wave-107 T1: per-slot persistent_mode in B=4
        bool b4_persistent_bmtp = false;  // Wave-108C: Batch-MTP K>=1 on persistent slots with GPU [/THINK] guard
        int coalesce_ms_override = -1; // >= 0 overrides NEFON_BATCH_COALESCE_MS
        bool mixed_resident_lora = false; // W110-C: per-step resident-LoRA selection for mixed cohorts
        bool rearm_hot_vram_on_drain = false; // W110-C: re-arm a spilled hot tier when the runner drains
        int cow_prefill_limit = 0;
        bool empty_eos_guard = true;
        bool kv_sieve_ghost = false; // Wave-154-B: opt-in w153c::SieveGhostCache prefix tracker (default OFF)
        std::function<bool()> solo_starvation_paused; // Wave-131-B: server-owned queue gate
    };

    struct BatchUnlockRuntimeStats {
        bool     enabled                   = false;
        uint64_t shared_lora_admits        = 0;
        uint64_t divergent_lora_rejects    = 0;
        uint64_t grammar_masked_steps      = 0;
        uint64_t spill_backpressure_rejects = 0;
    };

    struct Request {
        uint64_t rid = 0;
        std::vector<int64_t> prompt;
        NemoChonkGenParams params;
        uint64_t rng_state = 0;
        int max_new = 0;
        bool greedy = true;
        bool has_tools = false;
        bool start_in_think = false;
        std::string session_key;
        LiveSessionMonitor* live_monitor = nullptr;
        uint64_t live_turn_seq = 0;
        std::string session_id;
        std::string client_name;
        std::string effort;
        RequestEffortPlan effort_plan;
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        int32_t eos_id = 2;
        std::string lora_stack_id;
        std::string lora_adapter; // W110-C: effective cassette for per-step selection ("" = Base)
        batch_unlock::SlotGrammarHooks grammar_hooks;
        std::vector<int32_t> bias_ids;
        std::vector<float> bias_vals;
        // Per-slot thinking / nowait / early-exit state (isolated per slot).
        bool think_enabled = false;
        int think_limit = -1; // -1 = unlimited, 0 = zero-think immediate close, >0 = cap
        int64_t think_open_id = 34;
        int64_t think_close_id = 35;
        int64_t tool_calls_id = -1;
        std::vector<int64_t> think_close_toks;
        std::vector<int64_t> early_close_toks;
        float nowait_bias = 0.0f;
        float think_close_ramp = 0.0f;
        std::vector<int32_t> hesitation_ids;
        float mtp_think_exit_prob = 0.0f;
        float entropy_think_exit = 0.0f;
        int think_exit_min_tokens = 32;
        int think_exit_steps = 8;
        bool think_quoted_close_guard_enabled = true;
        std::function<std::string(int64_t)> decode_tok_fn;
        // Wave-107 T1: per-slot persistent verify / clock / tool-peek config (isolated per slot).
        bool persistent_enabled = false;
        bool persistent_continuous = false;
        bool persistent_tools_active = false;
        bool persistent_tools_budget_notice = false;
        bool persistent_tool_peek_enabled = true;
        int persistent_verify_passes = 0;
        int persistent_max_checks = PersistentVerifyController::kDefaultMaxContinuousNudges;
        int persistent_max_continuous_nudges = PersistentVerifyController::kDefaultMaxContinuousNudges;
        int persistent_max_tool_nudges = PersistentVerifyController::kDefaultMaxToolNudges;
        int persistent_min_headroom = 256;
        double persistent_timeout_s = 0.0;
        double persistent_clock_interval_s = 0.0;
        std::string persistent_cue_text;
        std::vector<int64_t> persistent_cue_ids;
        std::chrono::steady_clock::time_point persistent_start_time{};
        bool persistent_has_start_time = false;
        std::function<std::string(int64_t)> decode_one_fn;
        std::function<std::vector<int64_t>(const std::string&)> encode_fn;
    };

    HeteroStreamBatchRunner(Backend& backend, Options opt)
        : backend_(backend), opt_(normalize_options(opt)),
          scheduler_(make_scheduler_options(opt_)),
          resume_wake_(std::make_shared<SlotMailbox::ResumeWakeHook>()),
          sieve_ghost_(opt_.kv_sieve_ghost, w154b::kDefaultSieveGhostCap) {
        resume_wake_->cv = &cv_;
        const char* park = hf::env::get("NEFON_SERVE_IDLE_PARK");
        if (park && std::string_view(park) == "1")
            resume_wake_->progress = std::make_unique<w124_idle::ProgressWake>();
    }

    ~HeteroStreamBatchRunner() {
        stop();
        if (resume_wake_) resume_wake_->detach();
    }

    HeteroStreamBatchRunner(const HeteroStreamBatchRunner&) = delete;
    HeteroStreamBatchRunner& operator=(const HeteroStreamBatchRunner&) = delete;

    void start() {
        std::lock_guard<std::mutex> lk(stop_mtx_);
        if (!thread_.joinable()) {
            worker_done_signal_ = std::make_shared<w151a::BoundedJoinGuard::DoneSignal>();
            auto done_sig = worker_done_signal_;
            thread_ = std::thread([this, done_sig]() {
                w151a::BoundedJoinGuard::ScopedDoneNotifier notifier{done_sig};
                run_loop();
            });
        }
    }

    void stop() {
        std::lock_guard<std::mutex> lk(stop_mtx_);
        if (stop_called_) return;
        stop_called_ = true;
        stop_.store(true, std::memory_order_release);
        if (resume_wake_->progress) resume_wake_->progress->notify();
        {
            std::lock_guard<std::mutex> qlk(mu_);
            for (const auto& mb : live_mailboxes_) {
                if (mb) mb->request_abort();
            }
        }
        cv_.notify_all();
        (void)w151a::BoundedJoinGuard::join_with_timeout(
            thread_, worker_done_signal_, w151a::shutdown_join_timeout_ms(), "HeteroStreamBatchRunner");
        {
            std::lock_guard<std::mutex> qlk(mu_);
            for (const auto& mb : live_mailboxes_) {
                if (!mb || mb->finished()) continue;
                HeteroFinishInfo fi;
                fi.finish_reason = "stop";
                fi.aborted = true;
                fi.error = "server stopping";
                mb->set_finished(std::move(fi));
            }
            live_mailboxes_.clear();
            pending_.clear();
        }
        jobs_.clear();
        scheduler_.reset();
        active_slot_count_.store(0, std::memory_order_relaxed);
    }

    bool submit(Request&& req, std::shared_ptr<SlotMailbox>& out_mailbox) {
        if (stop_.load(std::memory_order_acquire)) return false;
        auto mb = std::make_shared<SlotMailbox>(
            static_cast<size_t>(opt_.mailbox_capacity),
            static_cast<size_t>(opt_.mailbox_resume_watermark));
        mb->set_resume_wake(resume_wake_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_acquire) || pending_.size() >= kMaxPending) {
                return false;
            }
            bool cohort_admitted = false;
            // W110-C: mixed resident cohorts select the adapter per decode step; the single
            // stack-id cohort lock does not apply.
            const bool lora_guard_on = (opt_.batch_hugepage_and_unlock || opt_.b4_allow_shared_lora) &&
                                       !opt_.mixed_resident_lora;
            if (lora_guard_on) {
                if (!lora_cohort_guard_.can_admit(req.lora_stack_id)) {
                    unlock_divergent_lora_rejects_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
            }
            if (opt_.batch_hugepage_and_unlock) {
                if constexpr (requires {
                        backend_.slot_hot_vram_cap();
                        backend_.batch_host_2mib_spill_ready();
                    }) {
                    const int cur_active = active_slot_count_.load(std::memory_order_relaxed) +
                                           static_cast<int>(pending_.size());
                    if (cur_active >= 1) {
                        batch_unlock::MultiSlotSpillInput sin{};
                        sin.unlock_enabled         = true;
                        sin.hot_vram_tier_active   = true;
                        sin.w49a_batch_decode      = true;
                        sin.max_batch_slots        = opt_.max_slots;
                        sin.active_slot_count      = cur_active;
                        sin.needed_slot_end        = static_cast<int>(req.prompt.size()) + std::max(1, req.max_new);
                        sin.hot_vram_tier_tokens   = backend_.slot_hot_vram_cap() * opt_.max_slots;
                        sin.slot_hot_vram_cap      = backend_.slot_hot_vram_cap();
                        sin.unlocked_host_slot_cap = opt_.slot_cap;
                        sin.host_2mib_spill_ready  = backend_.batch_host_2mib_spill_ready();
                        sin.is_admission_check     = true;
                        if (batch_unlock::evaluate_multislot_spill(sin) ==
                            batch_unlock::MultiSlotSpillAction::BackpressureRejectAdmission) {
                            unlock_spill_backpressure_rejects_.fetch_add(1u, std::memory_order_relaxed);
                            return false;
                        }
                    }
                }
            }
            if (lora_guard_on) {
                (void)lora_cohort_guard_.try_admit(req.lora_stack_id);
                cohort_admitted = true;
                if (!req.lora_stack_id.empty()) {
                    unlock_shared_lora_admits_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            if (backend_lora_guard_needed() || (lora_guard_on && !req.lora_adapter.empty())) {
                if (lora_phase_locked_ && lora_expect_think_ != req.start_in_think) {
                    if (cohort_admitted) lora_cohort_guard_.release_one();
                    return false;
                }
                lora_phase_locked_ = true;
                lora_expect_think_ = req.start_in_think;
            }
            Pending p;
            p.req = std::move(req);
            p.mailbox = mb;
            p.enq_tp = Clock::now();
            p.lora_cohort_counted = cohort_admitted;
            pending_.push_back(std::move(p));
            live_mailboxes_.insert(mb);
        }
        if (resume_wake_->progress) resume_wake_->progress->notify();
        cv_.notify_all();
        out_mailbox = std::move(mb);
        return true;
    }


    void notify_solo_starvation_changed() {
        cv_.notify_all();
        if (resume_wake_->progress) resume_wake_->progress->notify();
    }

    bool starvation_paused() const {
        return opt_.solo_starvation_paused && opt_.solo_starvation_paused();
    }
    bool stopping() const noexcept { return stop_.load(std::memory_order_acquire); }
    int active_slot_count() const noexcept { return active_slot_count_.load(std::memory_order_relaxed); }

    bool is_idle_for_rearm() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_slot_count_.load(std::memory_order_relaxed) == 0 &&
               pending_.empty() && live_mailboxes_.empty();
    }
    bool can_bypass_for_solo(const std::atomic<size_t>& in_flight) const {
        std::lock_guard<std::mutex> lk(mu_);
        // Mailboxes cover pending_, scheduler jobs and admission between those queues.
        return should_bypass_hetero_for_solo(true, active_slot_count(), live_mailboxes_.size(), in_flight.load());
    }

    std::vector<LiveSessionMonitor::QueuedRequestInfo> queued_snapshot() const {
        const auto now = Clock::now();
        std::vector<LiveSessionMonitor::QueuedRequestInfo> out;
        std::lock_guard<std::mutex> lk(mu_);
        out.reserve(waiting_jobs_snapshot_.size() + pending_.size());
        for (const auto& e : waiting_jobs_snapshot_) {
            LiveSessionMonitor::QueuedRequestInfo qi;
            qi.req_id = e.req_id;
            qi.session_id = e.session_id;
            qi.client = e.client;
            qi.effort = e.effort;
            qi.prompt_tokens = e.prompt_tokens;
            qi.waiting_s = std::max(0.0, std::chrono::duration<double>(now - e.enq_tp).count());
            out.push_back(std::move(qi));
        }
        for (const auto& p : pending_) {
            LiveSessionMonitor::QueuedRequestInfo qi;
            qi.req_id = p.req.rid;
            qi.session_id = p.req.session_id;
            qi.client = p.req.client_name;
            qi.effort = p.req.effort;
            qi.prompt_tokens = p.req.prompt.size();
            qi.waiting_s = std::max(0.0, std::chrono::duration<double>(now - p.enq_tp).count());
            out.push_back(std::move(qi));
        }
        for (size_t i = 0; i < out.size(); ++i) {
            out[i].queue_position = i + 1;
        }
        return out;
    }

    void active_lora_cohort_snapshot(bool& out_locked, std::string& out_stack_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        out_locked = lora_cohort_guard_.locked();
        out_stack_id = lora_cohort_guard_.active_stack_id();
    }

    BatchUnlockRuntimeStats batch_unlock_stats() const noexcept {
        BatchUnlockRuntimeStats st{};
        st.enabled                    = opt_.batch_hugepage_and_unlock;
        st.shared_lora_admits         = unlock_shared_lora_admits_.load(std::memory_order_relaxed);
        st.divergent_lora_rejects     = unlock_divergent_lora_rejects_.load(std::memory_order_relaxed);
        st.grammar_masked_steps       = unlock_grammar_masked_steps_.load(std::memory_order_relaxed);
        st.spill_backpressure_rejects = unlock_spill_backpressure_rejects_.load(std::memory_order_relaxed);
        return st;
    }

    batch_cow::BatchCowPrefixStats batch_cow_prefix_stats() const noexcept {
        batch_cow::BatchCowPrefixStats st{};
        st.enabled                 = opt_.batch_shared_cow_prefix;
        st.plans_built             = cow_plans_built_.load(std::memory_order_relaxed);
        st.shared_tokens_saved     = cow_shared_tokens_saved_.load(std::memory_order_relaxed);
        st.prefill_tokens_executed = cow_prefill_tokens_executed_.load(std::memory_order_relaxed);
        st.cow_splits              = cow_splits_.load(std::memory_order_relaxed);
        st.live_blocks             = cow_live_blocks_.load(std::memory_order_relaxed);
        st.total_refcount          = cow_total_refcount_.load(std::memory_order_relaxed);
        st.active_slots            = cow_active_slots_.load(std::memory_order_relaxed);
        st.blocks_allocated        = cow_blocks_allocated_.load(std::memory_order_relaxed);
        st.blocks_freed            = cow_blocks_freed_.load(std::memory_order_relaxed);
        return st;
    }

    // WAVE-145-B: lock-free snapshot for the /api/stats "batch_cow_fsm" block.
    batch_cow::GuardedFsmStats batch_cow_fsm_stats() const noexcept {
        batch_cow::GuardedFsmStats st{};
        st.enabled                = cow_fsm_active();
        st.blocks_sealed          = cow_fsm_blocks_sealed_.load(std::memory_order_relaxed);
        st.blocks_shared          = cow_fsm_blocks_shared_.load(std::memory_order_relaxed);
        st.cow_splits             = cow_fsm_cow_splits_.load(std::memory_order_relaxed);
        st.raw_blocked            = cow_fsm_raw_blocked_.load(std::memory_order_relaxed);
        st.tokens_saved           = cow_fsm_tokens_saved_.load(std::memory_order_relaxed);
        st.attaches               = cow_fsm_attaches_.load(std::memory_order_relaxed);
        st.uaf_blocked            = cow_fsm_uaf_blocked_.load(std::memory_order_relaxed);
        st.cancelled_unsealed     = cow_fsm_cancelled_unsealed_.load(std::memory_order_relaxed);
        st.blocks_allocated       = cow_fsm_blocks_allocated_.load(std::memory_order_relaxed);
        st.blocks_freed           = cow_fsm_blocks_freed_.load(std::memory_order_relaxed);
        st.live_blocks            = cow_fsm_live_blocks_.load(std::memory_order_relaxed);
        st.live_slots             = cow_fsm_live_slots_.load(std::memory_order_relaxed);
        st.total_refcount         = cow_fsm_total_refcount_.load(std::memory_order_relaxed);
        return st;
    }

    // WAVE-145-B: exact zero-sync host-draft fusion counters (hybrid V-Cache rows).
    struct W145bZeroSyncStats {
        uint64_t hybrid_armed_rows = 0;   // rows whose V-Cache (W144-B) candidate was published pre-MTP
        uint64_t hybrid_fused_rows = 0;   // rows where the engine actually used it (v_res.trie_k > 0)
        uint64_t steps_injected    = 0;   // zero-sync-armed steps with >= 1 published host row
        uint64_t steps_eligible    = 0;   // MTP steps where the engine would honor a trie_fusion override
    };
    W145bZeroSyncStats w145b_zero_sync_stats() const noexcept {
        W145bZeroSyncStats st{};
        st.hybrid_armed_rows = zs_hybrid_armed_rows_.load(std::memory_order_relaxed);
        st.hybrid_fused_rows = zs_hybrid_fused_rows_.load(std::memory_order_relaxed);
        st.steps_injected    = zs_steps_injected_.load(std::memory_order_relaxed);
        st.steps_eligible    = zs_steps_eligible_.load(std::memory_order_relaxed);
        return st;
    }

    // Wave-153-E: lock-free telemetry snapshot for /api/stats.
    struct W153eStats {
        bool block_verify_2403_enabled = false;
        bool tool_text_unescape_copy_enabled = false;
        bool mtp_copy_follow_enabled = false;
        bool schnellspur_v2_wide_256_enabled = false;
        uint64_t b4_block_verify_2403_calls = 0;
        uint64_t b4_block_verify_2403_kept_tokens = 0;
        uint64_t b4_tool_text_blocks_scanned = 0;
        uint64_t b4_tool_text_blocks_changed = 0;
        uint64_t b4_tool_text_tokens_published = 0;
        uint64_t b4_mtp_copy_follow_calls = 0;
        uint64_t b4_mtp_copy_follow_tokens_added = 0;
        uint64_t b4_mtp_copy_follow_rcu_used = 0;
        uint64_t schnellspur_v2_wide_256_selected = 0;
        uint64_t schnellspur_v2_wide_256_backoffs = 0;
    };
    W153eStats w153e_stats() const noexcept {
        const auto& gt = w153e::telemetry();
        W153eStats st{};
        st.block_verify_2403_enabled = parse_b4_block_verify_2403_env();
        st.tool_text_unescape_copy_enabled = parse_b4_tool_text_unescape_copy_env();
        st.mtp_copy_follow_enabled = parse_b4_mtp_copy_follow_env();
        st.schnellspur_v2_wide_256_enabled = parse_schnellspur_v2_wide_256_env();
        st.b4_block_verify_2403_calls = gt.block_verify_calls.load(std::memory_order_relaxed);
        st.b4_block_verify_2403_kept_tokens = gt.block_verify_kept_tokens.load(std::memory_order_relaxed);
        st.b4_tool_text_blocks_scanned = w153e_tool_blocks_scanned_.load(std::memory_order_relaxed);
        st.b4_tool_text_blocks_changed = w153e_tool_blocks_changed_.load(std::memory_order_relaxed);
        st.b4_tool_text_tokens_published = w153e_tool_tokens_published_.load(std::memory_order_relaxed);
        st.b4_mtp_copy_follow_calls = w153e_follow_calls_.load(std::memory_order_relaxed);
        st.b4_mtp_copy_follow_tokens_added = w153e_follow_tokens_added_.load(std::memory_order_relaxed);
        st.b4_mtp_copy_follow_rcu_used = w153e_follow_rcu_used_.load(std::memory_order_relaxed);
        st.schnellspur_v2_wide_256_selected = gt.wide_copy_256_selected.load(std::memory_order_relaxed);
        st.schnellspur_v2_wide_256_backoffs = gt.wide_copy_256_backoffs.load(std::memory_order_relaxed);
        return st;
    }
    nlohmann::json w153e_stats_json() const {
        const W153eStats st = w153e_stats();
        return nlohmann::json{
            {"b4_block_verify_2403_enabled", st.block_verify_2403_enabled},
            {"b4_block_verify_2403_calls", st.b4_block_verify_2403_calls},
            {"b4_block_verify_2403_kept_tokens", st.b4_block_verify_2403_kept_tokens},
            {"b4_tool_text_unescape_copy_enabled", st.tool_text_unescape_copy_enabled},
            {"b4_tool_text_blocks_scanned", st.b4_tool_text_blocks_scanned},
            {"b4_tool_text_blocks_changed", st.b4_tool_text_blocks_changed},
            {"b4_tool_text_tokens_published", st.b4_tool_text_tokens_published},
            {"b4_mtp_copy_follow_enabled", st.mtp_copy_follow_enabled},
            {"b4_mtp_copy_follow_calls", st.b4_mtp_copy_follow_calls},
            {"b4_mtp_copy_follow_tokens_added", st.b4_mtp_copy_follow_tokens_added},
            {"b4_mtp_copy_follow_rcu_used", st.b4_mtp_copy_follow_rcu_used},
            {"schnellspur_v2_wide_256_enabled", st.schnellspur_v2_wide_256_enabled},
            {"schnellspur_v2_wide_256_selected", st.schnellspur_v2_wide_256_selected},
            {"schnellspur_v2_wide_256_backoffs", st.schnellspur_v2_wide_256_backoffs},
        };
    }

    // Wave-154-B: lock-free SIEVE_GHOST prefix cache telemetry snapshot for /api/stats.
    w154b::SieveGhostSnapshot kv_sieve_ghost_stats() const noexcept {
        return sieve_ghost_.snapshot();
    }
    nlohmann::json kv_sieve_ghost_stats_json() const {
        const w154b::SieveGhostSnapshot st = sieve_ghost_.snapshot();
        return nlohmann::json{
            {"enabled", st.enabled},
            {"hits", st.hits},
            {"misses", st.misses},
            {"ghost_hits", st.ghost_hits},
            {"promotions", st.promotions},
            {"evictions", st.evictions},
            {"size", st.size},
            {"capacity", st.capacity},
            {"ghost_size", st.ghost_size},
            {"hit_pointer_mutations", st.hit_pointer_mutations},
        };
    }

private:
    static constexpr size_t kMaxPending = 32;
    using Clock = std::chrono::steady_clock;

    static Options normalize_options(Options o) {
        o.max_slots = std::clamp(o.max_slots, 1, HeteroBatchScheduler::kMaxSlots);
        o.prefill_chunk_tokens = std::clamp(o.prefill_chunk_tokens, 512, 2048);
        o.mailbox_capacity = std::clamp(o.mailbox_capacity, 8, 1024);
        o.mailbox_resume_watermark =
            std::clamp(o.mailbox_resume_watermark, 1, std::max(1, o.mailbox_capacity - 1));
        return o;
    }

    static HeteroBatchScheduler::Options make_scheduler_options(const Options& o) {
        HeteroBatchScheduler::Options so;
        so.max_slots = o.max_slots;
        so.prefill_chunk_tokens = o.prefill_chunk_tokens;
        so.srpt_aging_ms = 2000;
        return so;
    }

    static uint64_t hetero_splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static double ms_between(Clock::time_point a, Clock::time_point b) noexcept {
        return std::max(0.0, std::chrono::duration<double, std::milli>(b - a).count());
    }

    static double us_between(Clock::time_point a, Clock::time_point b) noexcept {
        return std::max(0.0, std::chrono::duration<double, std::micro>(b - a).count());
    }

    int resolve_coalesce_ms() const noexcept {
        if (opt_.coalesce_ms_override >= 0) {
            return std::min(opt_.coalesce_ms_override, kBatchCoalesceMaxMs);
        }
        return resolve_batch_coalesce_ms();
    }

    struct Pending {
        Request req;
        std::shared_ptr<SlotMailbox> mailbox;
        Clock::time_point enq_tp{};
        double coalesce_wait_ms = 0.0;        // total enqueue->admission wait (backward compat)
        double coalesce_window_wait_ms = 0.0;  // actual coalesce window sleep (W137-E)
        bool lora_cohort_counted = false;
    };

    struct PendingOut {
        int64_t token_id = -1;
        std::shared_ptr<const TokenLogprobEntry> logprob;
        bool finish_after = false;
    };

    w143a::VCacheGrammarDrafter* vcache_drafter_ = nullptr; // W143-A: non-owning, server-owned

    struct ActiveSlot {
        Request req;
        std::shared_ptr<SlotMailbox> mailbox;
        int slot = -1;
        int suffix_len = 0;
        int mtp_suffix_len = 0;
        std::string lora_adapter; // W110-C: per-step resident-LoRA selection ("" = Base)
        int lora_idx = 0;         // W110-C: engine runtime_lora_index_of(lora_adapter)
        bool bmtp_live = false;
        int64_t pending_input = 0;
        std::unique_ptr<b4_splice::History> splice;
        std::unique_ptr<w134e::CpuSymbolSchemaTrieDrafter> symbol_trie; // W134-E: Stage-2 CPU SymbolTrie (0 B VRAM)
        std::unique_ptr<w153e::ToolTextSuffixIndex> tool_text_index;    // Wave-153-E: opt-in lazy 8192-tok normalizer
        std::unique_ptr<w154b::ToolTextFollowCache> tool_follow_cache;  // Wave-154-B: normalized tail + recent ring (0 B alloc when OFF)
        // W135-D: per-slot SymbolTrie acceptance EMA + cooldown (reset on new request / fresh slot).
        double w135d_trie_acc_ema = 0.75;
        uint32_t w135d_trie_drafted_tokens = 0;
        int w135d_trie_backoff_remaining = 0;
        int emitted = 0;
        int max_new = 0;
        bool greedy = true;
        uint64_t rng = 0;
        bool prefill_done = false;
        w124::Prefill prefill;
        double prefill_ms = 0.0;
        double coalesce_wait_ms = 0.0;        // total enqueue->admission wait (backward compat)
        double coalesce_window_wait_ms = 0.0;  // actual coalesce window sleep (W137-E)
        double queue_ms = 0.0;
        Clock::time_point enq_tp{};
        Clock::time_point admit_tp{};
        Clock::time_point prefill_start_tp{};
        Clock::time_point decode_start_tp{};
        bool decode_clock_started = false; // Wave-115 P0 (BUG 2): set by the first decode step of this slot
        Clock::time_point stalled_since{};
        size_t stalled_depth = 0;
        size_t cow_prefix_hit = 0;
        bool answer_started = false;
        bool just_closed_think = false;
        uint64_t steps = 0;
        uint64_t spec_steps = 0;
        uint64_t spec_verified = 0;
        uint64_t spec_accepted = 0;
        int observed_batch = 1;
        uint64_t batch_size_sum = 0;
        uint64_t batch_tok_sum = 0;
        double batch_decode_us_sum = 0.0;
        bool has_deferred = false;
        int64_t deferred_tok = -1;
        std::shared_ptr<const TokenLogprobEntry> deferred_lp;
        bool finish_after_deferred = false;
        std::deque<PendingOut> pending_out_q;
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        int32_t eos_id = 2;
        bool lora_cohort_counted = false;
        batch_unlock::SlotGrammarHooks grammar_hooks;
        std::vector<int32_t> bias_ids;
        std::vector<float> bias_vals;
        std::unordered_map<int32_t, int32_t> pen_counts;
        // Per-slot thinking / nowait / early-exit state (never shared across slots).
        bool think_enabled = false;
        bool in_think = false;
        bool think_fired = false;
        int think_used = 0;
        int think_limit = -1;
        int64_t think_open_id = 34;
        int64_t think_close_id = 35;
        int64_t tool_calls_id = -1;
        std::vector<int64_t> think_close_toks;
        std::vector<int64_t> early_close_toks;
        std::vector<int64_t> force_toks;
        size_t force_pos = 0;
        std::vector<int32_t> hesitation_ids;
        NoWaitBiasController nowait{};
        ThinkEarlyExitController early_exit{};
        ThinkQuotedCloseGuard quoted_close_guard{false};
        // Wave-107 T1: strictly per-slot persistent verify / clock / tool-peek state.
        bool persistent_enabled = false;
        PersistentVerifyController persistent_ctrl{};
        uint64_t persistent_tool_peek_bypasses = 0;
        bool pending_persistent_tool_peek = false;
        bool pending_persistent_cue_inject = false;
        bool pending_persistent_clock_inject = false;
        std::string last_think_piece;
        // W136-D: CONTRACT_13 conformal joint think-stopper (default OFF, 0 B VRAM).
        bool conformal_think_stop_enabled = false;
        bool conformal_think_hard_tier = false;
        nemochonk::w136d::ConformalJointThinkStopper conformal_think_stopper{};
        double conformal_think_close_boost = 0.0;
        bool conformal_think_force_close_pending = false;
        uint32_t conformal_think_repeat_window_hits = 0;
        uint32_t conformal_think_repeat_window_total = 0;
        std::array<int64_t, 32> conformal_think_recent_tokens{};
        uint8_t conformal_think_recent_len = 0;
        uint8_t conformal_think_recent_pos = 0;
    };

    Backend& backend_;
    Options opt_;
    HeteroBatchScheduler scheduler_;

    struct QueuedEntry {
        uint64_t req_id = 0;
        std::string session_id;
        std::string client;
        std::string effort;
        size_t prompt_tokens = 0;
        Clock::time_point enq_tp{};
    };

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<SlotMailbox::ResumeWakeHook> resume_wake_;
    std::atomic<bool> stop_{false};
    std::atomic<int> active_slot_count_{0};
    std::deque<Pending> pending_;
    std::vector<QueuedEntry> waiting_jobs_snapshot_;
    std::unordered_set<std::shared_ptr<SlotMailbox>> live_mailboxes_;
    bool lora_phase_locked_ = false;
    bool lora_expect_think_ = false;
    batch_unlock::SharedLoraCohortGuard lora_cohort_guard_{};
    std::atomic<uint64_t> unlock_shared_lora_admits_{0};
    std::atomic<uint64_t> unlock_divergent_lora_rejects_{0};
    std::atomic<uint64_t> unlock_grammar_masked_steps_{0};
    std::atomic<uint64_t> unlock_spill_backpressure_rejects_{0};

    // Runner-thread-only state.
    std::unordered_map<uint64_t, Pending> jobs_;
    std::array<std::unique_ptr<ActiveSlot>, HeteroBatchScheduler::kMaxSlots> active_{};
    double batch_lease_queue_ms_ = 0.0;
    batch_cow::BatchCowPrefixTree cow_tree_{batch_cow::kDefaultBlockSize};
    std::atomic<uint64_t> cow_plans_built_{0};
    std::atomic<uint64_t> cow_shared_tokens_saved_{0};
    std::atomic<uint64_t> cow_prefill_tokens_executed_{0};
    std::atomic<uint64_t> cow_splits_{0};
    std::atomic<size_t>   cow_live_blocks_{0};
    std::atomic<size_t>   cow_total_refcount_{0};
    std::atomic<size_t>   cow_active_slots_{0};
    std::atomic<uint64_t> cow_blocks_allocated_{0};
    std::atomic<uint64_t> cow_blocks_freed_{0};

    void sync_cow_stats() noexcept {
        cow_splits_.store(cow_tree_.cow_splits(), std::memory_order_relaxed);
        cow_live_blocks_.store(cow_tree_.live_blocks(), std::memory_order_relaxed);
        cow_total_refcount_.store(cow_tree_.total_refcount(), std::memory_order_relaxed);
        cow_active_slots_.store(cow_tree_.live_slots(), std::memory_order_relaxed);
        cow_blocks_allocated_.store(cow_tree_.blocks_allocated(), std::memory_order_relaxed);
        cow_blocks_freed_.store(cow_tree_.blocks_freed(), std::memory_order_relaxed);
    }

    // ---- WAVE-145-B (N96-H41A): guarded CoW-under-interleave FSM (runner-thread only) ----------
    batch_cow::GuardedCowInterleaveFsm cow_fsm_{batch_cow::kDefaultBlockSize};
    std::atomic<uint64_t> cow_fsm_blocks_sealed_{0};
    std::atomic<uint64_t> cow_fsm_blocks_shared_{0};
    std::atomic<uint64_t> cow_fsm_cow_splits_{0};
    std::atomic<uint64_t> cow_fsm_raw_blocked_{0};
    std::atomic<uint64_t> cow_fsm_tokens_saved_{0};
    std::atomic<uint64_t> cow_fsm_attaches_{0};
    std::atomic<uint64_t> cow_fsm_uaf_blocked_{0};
    std::atomic<uint64_t> cow_fsm_cancelled_unsealed_{0};
    std::atomic<uint64_t> cow_fsm_blocks_allocated_{0};
    std::atomic<uint64_t> cow_fsm_blocks_freed_{0};
    std::atomic<size_t>   cow_fsm_live_blocks_{0};
    std::atomic<size_t>   cow_fsm_live_slots_{0};
    std::atomic<size_t>   cow_fsm_total_refcount_{0};
    // ---- WAVE-145-B: zero-sync host-draft (W144-B hybrid / W144-E RCU) fusion counters ----------
    std::atomic<uint64_t> zs_hybrid_armed_rows_{0};
    std::atomic<uint64_t> zs_hybrid_fused_rows_{0};
    std::atomic<uint64_t> zs_steps_injected_{0};
    std::atomic<uint64_t> zs_steps_eligible_{0};
    // ---- WAVE-145-B: non-owning CCD0 RCU repo-trie bridge (server-owned) ------------------------
    w144e::RcuRepoTrieBridge* rcu_repo_trie_ = nullptr;
    // ---- Wave-153-E: lock-free ToolText / MtpCopyFollow counters --------------------------------
    std::atomic<uint64_t> w153e_tool_blocks_scanned_{0};
    std::atomic<uint64_t> w153e_tool_blocks_changed_{0};
    std::atomic<uint64_t> w153e_tool_tokens_published_{0};
    std::atomic<uint64_t> w153e_follow_calls_{0};
    std::atomic<uint64_t> w153e_follow_tokens_added_{0};
    std::atomic<uint64_t> w153e_follow_rcu_used_{0};
    // ---- Wave-154-B: opt-in SIEVE_GHOST KV/prefix admission & eviction tracker (default OFF) ----
    w154b::LiveSieveGhostTracker sieve_ghost_;

    // The FSM is the interleave-safe extension of the static CoW tree: both flags are required.
    bool cow_fsm_active() const noexcept {
        return opt_.batch_cow_interleave_fsm && opt_.batch_shared_cow_prefix;
    }

    void sync_cow_fsm_stats() noexcept {
        const batch_cow::GuardedFsmStats st = cow_fsm_.stats();
        cow_fsm_blocks_sealed_.store(st.blocks_sealed, std::memory_order_relaxed);
        cow_fsm_blocks_shared_.store(st.blocks_shared, std::memory_order_relaxed);
        cow_fsm_cow_splits_.store(st.cow_splits, std::memory_order_relaxed);
        cow_fsm_raw_blocked_.store(st.raw_blocked, std::memory_order_relaxed);
        cow_fsm_tokens_saved_.store(st.tokens_saved, std::memory_order_relaxed);
        cow_fsm_attaches_.store(st.attaches, std::memory_order_relaxed);
        cow_fsm_uaf_blocked_.store(st.uaf_blocked, std::memory_order_relaxed);
        cow_fsm_cancelled_unsealed_.store(st.cancelled_unsealed, std::memory_order_relaxed);
        cow_fsm_blocks_allocated_.store(st.blocks_allocated, std::memory_order_relaxed);
        cow_fsm_blocks_freed_.store(st.blocks_freed, std::memory_order_relaxed);
        cow_fsm_live_blocks_.store(st.live_blocks, std::memory_order_relaxed);
        cow_fsm_live_slots_.store(st.live_slots, std::memory_order_relaxed);
        cow_fsm_total_refcount_.store(st.total_refcount, std::memory_order_relaxed);
    }

    // Compatibility class two slots must share for a 256-tok prefix block fork to be bit-exact:
    // LoRA cassette, effective effort, V4 skip / turbo tags, persistent mode and the decensor
    // (think) state + ids that shape every prefill row. Any difference => independent prefill.
    static uint64_t cow_fsm_compat_key(const ActiveSlot& s, const w124::Prefill& p) noexcept {
        uint64_t h = 0xcbf29ce484222325ull; // FNV-1a
        auto mix = [&](char c) noexcept {
            h ^= static_cast<uint64_t>(static_cast<unsigned char>(c));
            h *= 0x100000001b3ull;
        };
        for (char c : s.lora_adapter) mix(c);
        mix('|');
        for (char c : s.req.effort_plan.effective_effort) mix(c);
        mix('|');
        mix(p.skip ? 's' : 'S');
        mix(p.turbo ? 't' : 'T');
        mix((s.persistent_enabled || s.req.params.persistent_mode) ? 'p' : 'P');
        mix(s.in_think ? 'h' : 'H');
        h ^= static_cast<uint64_t>(s.think_open_id) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(s.think_close_id) * 0xbf58476d1ce4e5b9ull;
        return batch_cow::splitmix64_mix(h);
    }

    // WAVE-145-B: register a fresh slot with the FSM and attach it to the longest SEALED_RO / SHARED
    // chain of another STILL-PREFILLING slot whose cursor sits exactly on the boundary. The copy is
    // bracketed by begin_read()/end_read() so a mid-copy cancel of the source can never free the
    // blocks under the reader (0 UAF). Anything else falls back to independent prefill.
    void cow_fsm_register_and_attach(int slot, ActiveSlot& s, w124::Prefill& p) {
        const int64_t* ids = s.req.prompt.data();
        const size_t n = static_cast<size_t>(p.total);
        if (!cow_fsm_.register_slot(slot, ids, n, cow_fsm_compat_key(s, p),
                                    static_cast<size_t>(std::max(0, p.aligned())))) {
            return;
        }
        if constexpr (!requires(Backend& be, int a, int b, int c) { be.copy_slot_prefix_from(a, b, c); }) {
            return;
        } else {
            const size_t restored = static_cast<size_t>(std::max(0, p.restored));
            const size_t max_tokens = static_cast<size_t>(std::max(0, p.aligned()));
            const batch_cow::AttachCandidate cand = cow_fsm_.find_attachable_prefix(slot, restored, max_tokens);
            if (!cand.ok) {
                sync_cow_fsm_stats();
                return;
            }
            if (!cow_fsm_.begin_read(slot, cand)) {
                sync_cow_fsm_stats();
                return;
            }
            try {
                backend_.copy_slot_prefix_from(cand.src_slot, slot, static_cast<int>(cand.tokens));
            } catch (...) {
                cow_fsm_.end_read(slot);
                sync_cow_fsm_stats();
                throw;
            }
            cow_fsm_.end_read(slot);
            cow_fsm_.attach(slot, cand, restored);
            p.cursor = static_cast<int>(cand.tokens);
            s.cow_prefix_hit = cand.tokens;
            s.mailbox->cached_tokens.store(cand.tokens);
            if (s.req.live_monitor && s.req.live_turn_seq) {
                s.req.live_monitor->mark_prefill_base(s.req.live_turn_seq, cand.tokens, 0, true);
            }
            sync_cow_fsm_stats();
        }
    }

    // ---- WAVE-145-B: W143-A token publish + W144-E RCU commit (decode thread, O(1), 0 allocs) ------
    // Identical to the legacy W143-A hook when the RCU bridge is null (single pointer test).
    void publish_committed_token(int slot, int64_t tok) noexcept {
        if (slot < 0) return;
        if (slot < HeteroBatchScheduler::kMaxSlots) {
            const auto& ptr = active_[static_cast<size_t>(slot)];
            if (ptr && ptr->tool_follow_cache) {
                ptr->tool_follow_cache->recent_tail.push(tok);
            }
        }
        if (slot >= w143a::kSlots) return;
        if (vcache_drafter_) vcache_drafter_->publish_token(slot, tok); // W143-A
        if (rcu_repo_trie_ && tok >= 0 && tok <= 0x7fffffff) {
            rcu_repo_trie_->on_commit(slot, static_cast<int32_t>(tok));
        }
    }

    // WAVE-145-B: cross-agent repo fallback / augmentation from the CCD0 RCU suffix-trie (wait-free,
    // 0 heap allocs). Only ever EXTENDS a short draft (never truncates one) and every proposed token
    // still goes through the unchanged exact GPU verify, so the sampled distribution is untouched.
    void rcu_augment_draft(int slot, w143a::Draft& d, int want_k) noexcept {
        if (!rcu_repo_trie_ || slot < 0 || slot >= w144e::kRcuBridgeSlots) return;
        const int k_max = std::clamp(want_k, 0, w143a::kMaxDraft);
        const int k0 = d.ready ? std::min(d.k, k_max) : 0;
        if (k0 >= k_max) return;
        int32_t ids[w143a::kMaxDraft] = {};
        for (int i = 0; i < k0; ++i) ids[i] = d.ids[i];
        const int k1 = rcu_repo_trie_->propose(slot, ids, k0, k_max);
        if (k1 <= k0) return;
        for (int i = k0; i < k1; ++i) d.ids[i] = ids[i];
        d.k = k1;
        // The W143-A K=0 gate floors confidence at min_confidence (0.60): an RCU-augmented chain
        // may certify only at that floor; the per-slot acceptance EMA remains the real protection.
        // Note: a drafter miss can publish ready=true, k=0, confidence=0.0f; only preserve the
        // drafter's confidence when it actually contributed prefix tokens (k0 > 0).
        d.confidence = std::min((d.ready && k0 > 0) ? d.confidence : 1.0f, w144e::kRcuAugmentConfidence);
        if (!d.ready || k0 == 0) d.source = w143a::Source::Suffix;
        d.ready = true;
    }

    std::mutex stop_mtx_;
    std::thread thread_;
    std::shared_ptr<w151a::BoundedJoinGuard::DoneSignal> worker_done_signal_;
    bool stop_called_ = false;

    void refresh_active_count() noexcept {
        int n = 0;
        for (const auto& s : active_) {
            if (s) ++n;
        }
        active_slot_count_.store(n, std::memory_order_relaxed);
        backend_.set_active_slots(n);
    }

    void finish_unadmitted_mailbox(const std::shared_ptr<SlotMailbox>& mb,
                                   bool aborted,
                                   bool preempted = false,
                                   const char* err = nullptr,
                                   double coalesce_wait_ms = 0.0,
                                   bool release_lora_cohort = false,
                                   bool retry_solo = false,
                                   const char* retry_solo_reason = nullptr,
                                   double coalesce_window_wait_ms = 0.0) {
        if (!mb) return;
        HeteroFinishInfo fi;
        fi.retry_solo = retry_solo;
        if (retry_solo && retry_solo_reason && retry_solo_reason[0]) {
            fi.retry_solo_reason = retry_solo_reason;
        }
        fi.finish_reason = "stop";
        fi.aborted = aborted;
        fi.preempted = preempted;
        fi.coalesce_wait_ms = coalesce_wait_ms;
        fi.coalesce_window_wait_ms = coalesce_window_wait_ms;
        if (err && err[0]) fi.error = err;
        {
            std::lock_guard<std::mutex> lk(mu_);
            live_mailboxes_.erase(mb);
            if (release_lora_cohort) lora_cohort_guard_.release_one();
            if (live_mailboxes_.empty() && pending_.empty()) lora_phase_locked_ = false;
        }
        mb->set_finished(std::move(fi));
    }

    bool backend_lora_guard_needed() const noexcept {
        if constexpr (requires { backend_.has_effective_runtime_lora(); }) {
            return backend_.has_effective_runtime_lora();
        } else {
            if (opt_.b4_studio_turbo) {
                if constexpr (requires { backend_.has_active_runtime_lora(); }) {
                    return static_cast<bool>(backend_.has_active_runtime_lora());
                }
            }
            return static_cast<bool>(backend_.has_any_runtime_lora());
        }
    }

    int backend_bmtp_max_k() const noexcept {
        if constexpr (requires { backend_.batch_mtp_max_k(); }) {
            return std::max(0, static_cast<int>(backend_.batch_mtp_max_k()));
        }
        return 0;
    }

    struct ScopedGreedyBans {
        Backend& be;
        bool active = false;
        int32_t prev_a = -1;
        int32_t prev_b = -1;
        ScopedGreedyBans(Backend& b, bool apply, int32_t ba, int32_t bb) noexcept : be(b) {
            if (!apply) return;
            if constexpr (requires { b.get_greedy_bans(prev_a, prev_b); b.set_greedy_bans(ba, bb); }) {
                b.get_greedy_bans(prev_a, prev_b);
                b.set_greedy_bans(ba, bb);
                active = true;
            } else {
                (void)ba;
                (void)bb;
            }
        }
        ~ScopedGreedyBans() noexcept {
            if (!active) return;
            if constexpr (requires { be.set_greedy_bans(prev_a, prev_b); }) {
                be.set_greedy_bans(prev_a, prev_b);
            }
        }
    };

    void finalize_slot(int slot, const char* reason, bool aborted, bool preempted = false,
                       const std::string& error = {}, bool reset_hw = true) {
        if (slot < 0 || slot >= HeteroBatchScheduler::kMaxSlots) return;
        auto& ptr = active_[static_cast<size_t>(slot)];
        if (!ptr) {
            scheduler_.finish_slot(slot);
            refresh_active_count();
            return;
        }
        ActiveSlot& s = *ptr;
        const bool was_prefilled = s.prefill_done || s.prefill.total > 0;
        HeteroFinishInfo fi;
        fi.finish_reason = (reason && reason[0]) ? reason : "stop";
        fi.error = error;
        fi.aborted = aborted;
        fi.preempted = preempted;
        fi.coalesce_wait_ms = s.coalesce_wait_ms;
        fi.coalesce_window_wait_ms = s.coalesce_window_wait_ms;
        fi.queue_ms = s.queue_ms + ms_between(s.enq_tp, s.admit_tp);
        if (s.prefill_done) {
            fi.prefill_ms = s.prefill_ms;
            fi.decode_ms = hf::nemochonk::w115::decode_ms_since_start(
                s.decode_clock_started, s.decode_start_tp, Clock::now());
        }
        fi.batch_size = std::max(1, s.observed_batch);
        fi.batch_size_avg = (s.steps > 0)
            ? (static_cast<double>(s.batch_size_sum) / static_cast<double>(s.steps))
            : 1.0;
        fi.batch_agg_tok_s = (s.batch_decode_us_sum > 0.0)
            ? (static_cast<double>(s.batch_tok_sum) / (s.batch_decode_us_sum / 1e6))
            : 0.0;
        fi.batch_mode = format_batch_mode(true, fi.batch_size);
        fi.batch_steps = s.steps;
        fi.spec_steps = s.spec_steps;
        fi.spec_verified = s.spec_verified;
        fi.spec_accepted = s.spec_accepted;
        fi.batch_shared_prefix_len = 0;
        fi.prefix_hit = s.mailbox->cached_tokens.load();
        fi.think_tokens = s.think_used;
        fi.think_forced = s.think_fired;
        fi.final_rng = s.rng;
        fi.has_final_rng = true;
        if (s.persistent_enabled) {
            fi.persistent_verify_passes_used = s.persistent_ctrl.passes_used;
            fi.persistent_cues_requested = s.persistent_ctrl.cues_requested;
            fi.persistent_cues_started = s.persistent_ctrl.cues_started;
            fi.persistent_cues_completed = s.persistent_ctrl.cues_completed;
            fi.persistent_cues_interrupted = s.persistent_ctrl.cues_interrupted;
            fi.persistent_tool_peek_bypasses = s.persistent_tool_peek_bypasses;
            fi.persistent_stop_reason = s.persistent_ctrl.stop_reason;
        }
        if (preempted) backend_.record_preemption();
        {
            std::lock_guard<std::mutex> lk(mu_);
            live_mailboxes_.erase(s.mailbox);
            if (s.lora_cohort_counted) {
                lora_cohort_guard_.release_one();
                s.lora_cohort_counted = false;
            }
            if (live_mailboxes_.empty() && pending_.empty()) lora_phase_locked_ = false;
        }
        s.mailbox->set_finished(std::move(fi));
        scheduler_.finish_slot(slot);
        if (opt_.batch_shared_cow_prefix) {
            cow_tree_.release_slot(slot);
            sync_cow_stats();
        }
        // WAVE-145-B: refcount-safe, out-of-order-safe slot release (cancels only this slot's
        // OWNER_PREFILLING blocks; sealed shared ancestors and other sharers are untouched).
        if (cow_fsm_active()) {
            cow_fsm_.release_slot(slot);
            sync_cow_fsm_stats();
        }
        ptr.reset();
        refresh_active_count();
        if (reset_hw && was_prefilled) {
            notify_slot_stop_tok(slot, -1);
            if constexpr (requires { backend_.reset_slot(slot); }) {
                try {
                    backend_.reset_slot(slot);
                } catch (...) {
                    backend_.record_batch_failure();
                }
            }
        }
    }

    bool any_active() const noexcept {
        for (const auto& s : active_) {
            if (s) return true;
        }
        return false;
    }

    void publish_waiting_jobs() {
        std::vector<QueuedEntry> snap;
        snap.reserve(jobs_.size());
        for (const auto& kv : jobs_) {
            const auto& p = kv.second;
            snap.push_back(QueuedEntry{
                p.req.rid, p.req.session_id, p.req.client_name, p.req.effort,
                p.req.prompt.size(), p.enq_tp});
        }
        std::sort(snap.begin(), snap.end(), [](const QueuedEntry& a, const QueuedEntry& b) {
            return a.enq_tp < b.enq_tp;
        });
        std::lock_guard<std::mutex> lk(mu_);
        waiting_jobs_snapshot_ = std::move(snap);
    }

    void take_pending_snapshot(bool stamp_wait_from_enqueue) {
        std::deque<Pending> incoming;
        const auto snap_tp = Clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            incoming.swap(pending_);
            for (const auto& p : incoming) {
                waiting_jobs_snapshot_.push_back(QueuedEntry{
                    p.req.rid, p.req.session_id, p.req.client_name, p.req.effort,
                    p.req.prompt.size(), p.enq_tp});
            }
        }
        bool changed = !incoming.empty();
        for (auto& p : incoming) {
            if (!p.mailbox || stop_.load(std::memory_order_acquire) ||
                p.mailbox->abort_requested() || p.mailbox->stop_requested()) {
                if (p.mailbox) {
                    finish_unadmitted_mailbox(
                        p.mailbox,
                        stop_.load(std::memory_order_acquire) || p.mailbox->abort_requested(),
                        false,
                        (stop_.load(std::memory_order_acquire) || p.mailbox->abort_requested())
                            ? "cancelled before admission" : nullptr,
                        p.coalesce_wait_ms,
                        p.lora_cohort_counted,
                        false,
                        nullptr,
                        p.coalesce_window_wait_ms);
                } else if (p.lora_cohort_counted) {
                    std::lock_guard<std::mutex> lk(mu_);
                    lora_cohort_guard_.release_one();
                }
                continue;
            }
            if (stamp_wait_from_enqueue) {
                p.coalesce_wait_ms = ms_between(p.enq_tp, snap_tp);
                p.coalesce_window_wait_ms = 0.0; // no coalesce window on mid-loop admission
            }
            const uint64_t rid = p.req.rid;
            const int prompt_tokens = static_cast<int>(p.req.prompt.size());
            const RequestPriority prio = p.req.params.priority;
            const Clock::time_point enq_tp = p.enq_tp;
            std::string sk = p.req.session_key;
            if (jobs_.find(rid) != jobs_.end()) {
                finish_unadmitted_mailbox(p.mailbox, true, false, "duplicate request id",
                                          p.coalesce_wait_ms, p.lora_cohort_counted,
                                          false, nullptr, p.coalesce_window_wait_ms);
                continue;
            }
            jobs_.emplace(rid, std::move(p));
            scheduler_.enqueue(rid, prompt_tokens, prio, enq_tp, std::move(sk));
        }
        if (changed) publish_waiting_jobs();
    }

    bool maybe_preempt_for_pending() {
        if (!opt_.studio_mode || scheduler_.pending_count() == 0 || scheduler_.free_slot_count() > 0) {
            return false;
        }
        const RequestPriority top_prio = scheduler_.highest_pending_priority();
        const int victim = scheduler_.find_preemptable_slot(top_prio);
        if (victim < 0) return false;
        finalize_slot(victim, "stop", true, true, {});
        return true;
    }

    bool admit_slots() {
        if (starvation_paused()) return false;
        // Wave-112 Track A (P0 #4): before admitting a fresh cohort under engine lease,
        // auto-rearm Hot-VRAM if a prior solo >131K turn left it spilled (never HTTP 500!).
        if (!any_active() && !jobs_.empty()) {
            if (!ensure_hot_vram_ready_for_fresh_cohort()) {
                return true;
            }
        }
        bool progress = false;
        for (;;) {
            if (starvation_paused()) break;
            (void)maybe_preempt_for_pending();
            const int slot = scheduler_.admit_next(Clock::now());
            if (slot < 0) break;
            const uint64_t rid = scheduler_.slot_rid(slot);
            auto it = jobs_.find(rid);
            if (it == jobs_.end()) {
                scheduler_.finish_slot(slot);
                continue;
            }
            Pending job = std::move(it->second);
            jobs_.erase(it);
            if (!job.mailbox || job.mailbox->abort_requested() || job.mailbox->stop_requested() ||
                stop_.load(std::memory_order_acquire)) {
                if (job.mailbox) {
                    finish_unadmitted_mailbox(
                        job.mailbox,
                        stop_.load(std::memory_order_acquire) || job.mailbox->abort_requested(),
                        false,
                        "cancelled before admission",
                        job.coalesce_wait_ms,
                        job.lora_cohort_counted,
                        false,
                        nullptr,
                        job.coalesce_window_wait_ms);
                } else if (job.lora_cohort_counted) {
                    std::lock_guard<std::mutex> lk(mu_);
                    lora_cohort_guard_.release_one();
                }
                scheduler_.finish_slot(slot);
                progress = true;
                continue;
            }
            // A solo turn may have rebound the cartridge while we waited for the lease.
            if constexpr (requires { backend_.matches_lora_stack(job.req.lora_stack_id); }) {
                // W110-C: mixed resident cohorts swap the cartridge per decode step.
                if (!opt_.mixed_resident_lora &&
                    !backend_.matches_lora_stack(job.req.lora_stack_id)) {
                    // Wave-112 Track A (P0 #2): when the batch runner is IDLE (!any_active())
                    // under engine lease, perform the 0 us hot-pool pointer swap / unload to ""
                    // BEFORE checking matches_lora_stack() so idle transitions (slot3b -> "",
                    // slot3b -> slot3a, "" -> slot3a) admit cleanly instead of bouncing all 4
                    // concurrent arrivals back to serial solo!
                    const bool idle_swap_allowed =
                        !any_active() &&
                        (opt_.b4_allow_shared_lora || opt_.batch_hugepage_and_unlock) &&
                        (job.req.params.lora_phase_override < 0);
                    if (idle_swap_allowed) {
                        if constexpr (requires { backend_.set_active_lora(std::string_view{}); }) {
                            bool can_bind = job.req.lora_adapter.empty();
                            if (!can_bind) {
                                if constexpr (requires { backend_.lora_hot_resident(std::string_view{}); }) {
                                    can_bind = backend_.lora_hot_resident(job.req.lora_adapter);
                                } else {
                                    can_bind = true;
                                }
                            }
                            if (can_bind) {
                                backend_.set_active_lora(job.req.lora_adapter);
                            }
                        }
                    }
                    if (!backend_.matches_lora_stack(job.req.lora_stack_id)) {
                        finish_unadmitted_mailbox(job.mailbox, false, false, nullptr,
                                                  job.coalesce_wait_ms, job.lora_cohort_counted, true,
                                                  "divergent_lora_stack",
                                                  job.coalesce_window_wait_ms);
                        scheduler_.finish_slot(slot);
                        progress = true;
                        continue;
                    }
                }
            }
            auto s = std::make_unique<ActiveSlot>();
            s->slot = slot;
            s->enq_tp = job.enq_tp;
            s->admit_tp = Clock::now();
            s->coalesce_wait_ms = job.coalesce_wait_ms;
            s->coalesce_window_wait_ms = job.coalesce_window_wait_ms;
            s->queue_ms = batch_lease_queue_ms_;
            s->mailbox = job.mailbox;
            s->greedy = job.req.greedy;
            s->max_new = std::max(1, job.req.max_new);
            s->rng = job.req.rng_state;
            s->banned_tok = job.req.banned_tok;
            s->banned_tok2 = job.req.banned_tok2;
            s->eos_id = job.req.eos_id;
            s->lora_cohort_counted = job.lora_cohort_counted;
            // W110-C: effective cassette for per-step resident-LoRA selection.
            s->lora_adapter = job.req.lora_adapter;
            if (opt_.mixed_resident_lora) {
                if constexpr (requires { backend_.runtime_lora_index(job.req.lora_adapter); }) {
                    s->lora_idx = std::max(0, backend_.runtime_lora_index(job.req.lora_adapter));
                }
            }
            if (opt_.batch_hugepage_and_unlock && job.req.grammar_hooks.active()) {
                s->grammar_hooks = std::move(job.req.grammar_hooks);
            }
            s->bias_ids = std::move(job.req.bias_ids);
            s->bias_vals = std::move(job.req.bias_vals);
            s->think_enabled = job.req.think_enabled;
            s->in_think = job.req.start_in_think && job.req.think_enabled;
            s->think_limit = job.req.think_limit;
            s->think_open_id = job.req.think_open_id;
            s->think_close_id = job.req.think_close_id;
            s->tool_calls_id = job.req.has_tools ? job.req.tool_calls_id : -1;
            s->think_close_toks = std::move(job.req.think_close_toks);
            s->early_close_toks = std::move(job.req.early_close_toks);
            s->hesitation_ids = std::move(job.req.hesitation_ids);
            s->nowait.nowait_bias = std::max(0.0f, job.req.nowait_bias);
            s->nowait.think_close_ramp = std::max(0.0f, job.req.think_close_ramp);
            s->nowait.think_close_id = static_cast<int32_t>(s->think_close_id);
            s->nowait.hesitation_ids = s->hesitation_ids.empty() ? nullptr : &s->hesitation_ids;
            s->early_exit.mtp_think_exit_prob = job.req.mtp_think_exit_prob;
            s->early_exit.entropy_think_exit = job.req.entropy_think_exit;
            s->early_exit.min_think_tokens = job.req.think_exit_min_tokens;
            s->early_exit.entropy_steps = job.req.think_exit_steps;
            s->early_exit.think_close_id = s->think_close_id;
            s->quoted_close_guard.reset(
                job.req.think_quoted_close_guard_enabled && static_cast<bool>(job.req.decode_tok_fn));
            // W136-D: CONTRACT_13 conformal joint think-stopper (default OFF, 0 B VRAM).
            // Reset cleanly on request start / slot reuse (fresh ActiveSlot) and configure
            // only when explicitly enabled. Persistent-locked slots keep legacy think handling.
            {
                const bool w136d_env = ::hf::nemochonk::specsplice_k12::parse_bool_env(
                    hf::env::get("NEFON_CONFORMAL_THINK_STOP"));
                const bool persistent_locked = b4_persistent_batch_gate_active(
                    opt_.studio_mode, opt_.b4_studio_turbo, opt_.b4_persistent_batch)
                    && job.req.persistent_enabled
                    && s->think_enabled && s->think_close_id >= 0;
                s->conformal_think_stop_enabled = w136d_env && s->think_enabled && !persistent_locked;
                s->conformal_think_hard_tier = job.req.persistent_enabled; // conservative: persistent/hard-tier budgeted requests
                s->conformal_think_close_boost = 0.0;
                s->conformal_think_force_close_pending = false;
                s->conformal_think_repeat_window_hits = 0;
                s->conformal_think_repeat_window_total = 0;
                if (s->conformal_think_stop_enabled) {
                    auto parse_i32_env = [](const char* raw, int def, int lo, int hi) noexcept -> int {
                        if (!raw || !*raw) return def;
                        char* end = nullptr;
                        const long v = std::strtol(raw, &end, 10);
                        if (end == raw || (end && *end != '\0')) return def;
                        if (v < static_cast<long>(lo)) return lo;
                        if (v > static_cast<long>(hi)) return hi;
                        return static_cast<int>(v);
                    };
                    nemochonk::w136d::ConformalJointThinkStopConfig cfg{};
                    cfg.mode = "joint_conformal";
                    cfg.min_think_tokens_before_stop = parse_i32_env(
                        hf::env::get("NEFON_CONFORMAL_THINK_FLOOR_NORMAL"), 64, 0, 65536);
                    cfg.hard_tier_floor_tokens = parse_i32_env(
                        hf::env::get("NEFON_CONFORMAL_THINK_FLOOR_HARD"), 256, 0, 65536);
                    // Hard cap: follow the request think limit when finite, else default 2048.
                    if (s->think_limit > 0) cfg.hard_cap_tokens = s->think_limit;
                    nemochonk::w136d::StopperError cfg_err = nemochonk::w136d::StopperError::Ok;
                    s->conformal_think_stopper = nemochonk::w136d::ConformalJointThinkStopper(cfg, &cfg_err);
                    if (cfg_err != nemochonk::w136d::StopperError::Ok || !s->conformal_think_stopper.ok()) {
                        // Fail closed: disable the stopper rather than running with bad config.
                        s->conformal_think_stop_enabled = false;
                        s->conformal_think_stopper.reset();
                    }
                } else {
                    s->conformal_think_stopper.reset();
                }
            }
            const bool allow_persistent_slot =
                b4_persistent_batch_gate_active(
                    opt_.studio_mode, opt_.b4_studio_turbo, opt_.b4_persistent_batch);
            if (allow_persistent_slot && job.req.persistent_enabled &&
                s->think_enabled && s->think_close_id >= 0) {
                s->persistent_enabled = true;
                auto& pc = s->persistent_ctrl;
                pc.continuous = job.req.persistent_continuous;
                pc.has_active_tools = job.req.persistent_tools_active;
                pc.tools_budget_notice = job.req.persistent_tools_budget_notice;
                pc.anti_loop_enabled = job.req.params.persistent_mode;
                if (pc.anti_loop_enabled && !job.req.prompt.empty()) {
                    pc.loop_detector.seed_prompt_tokens(job.req.prompt.data(), job.req.prompt.size());
                }
                pc.max_continuous_nudges = std::clamp(job.req.persistent_max_continuous_nudges, 0, 32);
                pc.max_checks = std::clamp(job.req.persistent_max_checks, 0, 32);
                pc.max_tool_nudges = std::clamp(
                    job.req.persistent_max_tool_nudges, 0, PersistentVerifyController::kMaxToolNudgesCap);
                pc.cues_suppressed = (pc.max_continuous_nudges == 0);
                pc.passes_remaining = job.req.persistent_continuous
                    ? 0
                    : std::clamp(job.req.persistent_verify_passes, 0, 32);
                pc.min_headroom = std::max(64, job.req.persistent_min_headroom);
                pc.think_close_id = s->think_close_id;
                pc.timeout_s = std::clamp(job.req.persistent_timeout_s, 0.0, 86400.0);
                if (job.req.persistent_clock_interval_s > 0.0) {
                    pc.clock_interval_s = std::clamp(job.req.persistent_clock_interval_s, 1.0, 86400.0);
                } else if (pc.timeout_s >= 60.0) {
                    pc.clock_interval_s = std::max(30.0, pc.timeout_s / 4.0);
                }
                pc.cue_text = job.req.persistent_cue_text;
                pc.cue_ids = job.req.persistent_cue_ids;
                pc.think_phase = s->in_think
                    ? PersistentVerifyController::ThinkPhase::Thinking
                    : PersistentVerifyController::ThinkPhase::AwaitOpen;
                pc.start_clock(job.req.persistent_has_start_time ? job.req.persistent_start_time : Clock::now());
            }
            s->req = std::move(job.req);
            if (b4_splice::enabled() && opt_.b4_studio_turbo && backend_bmtp_max_k() >= 2)
                s->splice = std::make_unique<b4_splice::History>(
                s->req.prompt, s->max_new, b4_splice::Config::from_env());
            // W134-E (default OFF): build the CPU SymbolTrie drafter alongside the SpecSplice history
            // (one-time < 3 ms CPU index of the prompt tail; updated on every committed token).
            if (w134e::threeway_fusion_enabled() && opt_.b4_studio_turbo && backend_bmtp_max_k() >= 1) {
                s->symbol_trie = std::make_unique<w134e::CpuSymbolSchemaTrieDrafter>();
                const size_t n_toks = std::min<size_t>(16384, s->req.prompt.size());
                s->symbol_trie->insert_sequence(s->req.prompt.data() + (s->req.prompt.size() - n_toks), n_toks);
            }
            // Wave-143-A (default OFF): arm the CCD0 drafter once, then reset + seed this slot's
            // 64K-token rolling window with the prompt tail. Both calls are O(1) publishes plus a
            // single notify; the worker does all indexing off the decode critical path.
            if (opt_.b4_studio_turbo && backend_bmtp_max_k() >= 1) {
                if (vcache_drafter_ && slot < w143a::kSlots) {
                    vcache_drafter_->reset_slot(slot);
                    const size_t n_toks = std::min<size_t>(w143a::kRingToks, s->req.prompt.size());
                    if (n_toks > 0) {
                        vcache_drafter_->seed_prompt(
                            slot, s->req.prompt.data() + (s->req.prompt.size() - n_toks), n_toks);
                    }
                }
            }
            // WAVE-145-B (default OFF): publish this request's repo/session prefix into the CCD0 RCU
            // suffix-trie. A changed leading prefix bumps the file's gen_epoch (stale-filter) and the
            // prompt tail's n-grams are handed to the background writer through the lock-free ring.
            // Anonymous requests are namespaced by their own leading tokens (no cross-repo bumping).
            if (rcu_repo_trie_ && slot < w144e::kRcuBridgeSlots && !s->req.prompt.empty()) {
                const size_t n_lead = std::min<size_t>(size_t{256}, s->req.prompt.size());
                const uint64_t prefix_key =
                    w144e::RcuRepoTrieBridge::hash_tokens(s->req.prompt.data(), n_lead);
                uint64_t session_key = 0;
                if (!s->req.session_id.empty()) {
                    session_key = static_cast<uint64_t>(std::hash<std::string>{}(s->req.session_id));
                } else if (!s->req.client_name.empty()) {
                    session_key = static_cast<uint64_t>(std::hash<std::string>{}(s->req.client_name)) ^
                                  0x5bd1e9955bd1e995ull;
                }
                if (session_key == 0) session_key = prefix_key ^ 0x9e3779b97f4a7c15ull;
                (void)rcu_repo_trie_->on_prompt(slot, session_key, prefix_key, s->req.prompt.data(),
                                                s->req.prompt.size());
            }
            // Wave-154-B: opt-in SIEVE_GHOST prefix admission/eviction tracking (0% cost when OFF).
            if (sieve_ghost_.enabled() && !s->req.prompt.empty()) {
                const size_t n_lead = std::min<size_t>(size_t{256}, s->req.prompt.size());
                const uint64_t pkey = w154b::hash_prefix_key(s->req.prompt.data(), n_lead);
                (void)sieve_ghost_.on_prefix_access(pkey, static_cast<uint64_t>(s->req.prompt.size()));
            }
            // Wave-153-E + Wave-154-B (default OFF): lazy JSON unescape + line-number strip over
            // <= 2 tail blocks (<= 16K tokens, including 1 partial block for prompts < 8192 toks).
            // Runs unconditionally on prefix-cache hits and even when rcu_repo_trie_ is null so
            // normalized tokens always feed follow() and (when armed) the RCU repo-trie.
            const bool w154b_tool_on = parse_b4_tool_text_unescape_copy_env();
            const bool w154b_follow_on = parse_b4_mtp_copy_follow_env();
            if ((w154b_tool_on || w154b_follow_on) && !s->req.prompt.empty()) {
                s->tool_follow_cache = std::make_unique<w154b::ToolTextFollowCache>();
                s->tool_follow_cache->recent_tail.seed(s->req.prompt.data(), s->req.prompt.size());
            }
            if (w154b_tool_on && !s->req.prompt.empty() &&
                s->req.decode_one_fn && s->req.encode_fn) {
                s->tool_text_index = std::make_unique<w153e::ToolTextSuffixIndex>();
                const size_t n_lead = std::min<size_t>(size_t{256}, s->req.prompt.size());
                const uint64_t prefix_key =
                    w144e::RcuRepoTrieBridge::hash_tokens(s->req.prompt.data(), n_lead);
                uint64_t base_sess = 0;
                if (!s->req.session_id.empty()) {
                    base_sess = static_cast<uint64_t>(std::hash<std::string>{}(s->req.session_id));
                } else if (!s->req.client_name.empty()) {
                    base_sess = static_cast<uint64_t>(std::hash<std::string>{}(s->req.client_name)) ^
                                0x5bd1e9955bd1e995ull;
                }
                if (base_sess == 0) base_sess = prefix_key ^ 0x9e3779b97f4a7c15ull;
                const uint64_t norm_sess = base_sess ^ 0x7347a5e17347a5e1ull;
                std::vector<std::vector<int64_t>> tail_first_norm_blocks;
                tail_first_norm_blocks.reserve(w154b::kMaxToolTextTailBlocks);
                (void)s->tool_text_index->ingest_tail_blocks(
                    slot, s->req.prompt, /*max_blocks_to_scan=*/w154b::kMaxToolTextTailBlocks,
                    s->req.decode_one_fn, s->req.encode_fn,
                    [&](int sl, const std::vector<int64_t>& norm_toks) {
                        if (rcu_repo_trie_ && sl >= 0 && sl < w144e::kRcuBridgeSlots) {
                            const uint64_t nkey =
                                w144e::RcuRepoTrieBridge::hash_tokens(norm_toks.data(),
                                                                      std::min<size_t>(size_t{256}, norm_toks.size()));
                            (void)rcu_repo_trie_->on_prompt(sl, norm_sess, nkey,
                                                            norm_toks.data(), norm_toks.size());
                        }
                        if (tail_first_norm_blocks.size() < w154b::kMaxToolTextTailBlocks) {
                            tail_first_norm_blocks.push_back(norm_toks);
                        }
                    });
                if (s->tool_follow_cache && !tail_first_norm_blocks.empty()) {
                    s->tool_follow_cache->set_norm_blocks_chronological(tail_first_norm_blocks);
                }
                const auto& tst = s->tool_text_index->scheduler().stats();
                w153e_tool_blocks_scanned_.fetch_add(tst.blocks_attempted, std::memory_order_relaxed);
                w153e_tool_blocks_changed_.fetch_add(tst.blocks_changed, std::memory_order_relaxed);
                w153e_tool_tokens_published_.fetch_add(tst.tokens_published, std::memory_order_relaxed);
                w153e::telemetry().tool_text_blocks_scanned.fetch_add(tst.blocks_attempted, std::memory_order_relaxed);
                w153e::telemetry().tool_text_blocks_changed.fetch_add(tst.blocks_changed, std::memory_order_relaxed);
                w153e::telemetry().tool_text_tokens_published.fetch_add(tst.tokens_published, std::memory_order_relaxed);
            }
            if (s->req.live_monitor && s->req.live_turn_seq > 0) {
                s->req.live_monitor->assign_slot(s->req.live_turn_seq, slot, /*mark_prefill=*/false);
            }
            active_[static_cast<size_t>(slot)] = std::move(s);
            refresh_active_count();
            progress = true;
        }
        if (progress) publish_waiting_jobs();
        return progress;
    }

    bool service_slots() {
        bool progress = false;
        for (int slot = 0; slot < HeteroBatchScheduler::kMaxSlots; ++slot) {
            auto& ptr = active_[static_cast<size_t>(slot)];
            if (!ptr) continue;
            ActiveSlot& s = *ptr;
            if (s.mailbox->abort_requested()) {
                finalize_slot(slot, "stop", true, false, "client aborted");
                progress = true;
                continue;
            }
            if (s.mailbox->stop_requested()) {
                finalize_slot(slot, "stop", false, false, {});
                progress = true;
                continue;
            }
            if (s.mailbox->consume_force_close_think() && s.in_think && s.force_toks.empty()) {
                const auto& seq = !s.early_close_toks.empty() ? s.early_close_toks : s.think_close_toks;
                if (!seq.empty()) {
                    if (s.persistent_enabled) s.persistent_ctrl.disable_for_turn("anti_loop");
                    s.force_toks = seq;
                    s.force_pos = 0;
                    progress = true;
                }
            }
            if (!s.prefill_done) continue;
            const size_t depth = s.mailbox->size();
            if (depth >= s.mailbox->capacity() ||
                ((s.has_deferred || scheduler_.slot_phase(slot) == HeteroBatchScheduler::Phase::Paused) &&
                 depth > s.mailbox->resume_watermark())) {
                const auto now = Clock::now();
                if (s.stalled_since == Clock::time_point{} || depth < s.stalled_depth)
                    s.stalled_since = now;
                s.stalled_depth = depth;
                if (now - s.stalled_since >= std::chrono::seconds(60)) {
                    finalize_slot(slot, "stop", true, false, "stream stalled for 60s");
                    progress = true;
                    continue;
                }
            } else {
                s.stalled_since = {};
            }
            if (s.has_deferred) {
                if (s.mailbox->can_resume() &&
                    s.mailbox->try_push(s.deferred_tok, s.deferred_lp)) {
                    s.has_deferred = false;
                    s.deferred_lp.reset();
                    s.emitted += 1;
                    progress = true;
                    if (s.finish_after_deferred) {
                        finalize_slot(slot, "length", false, false, {});
                        continue;
                    }
                    while (!s.pending_out_q.empty() && !s.mailbox->full()) {
                        PendingOut& po = s.pending_out_q.front();
                        if (!s.mailbox->try_push(po.token_id, po.logprob)) break;
                        const bool fin_now = po.finish_after;
                        s.pending_out_q.pop_front();
                        s.emitted += 1;
                        if (fin_now) {
                            finalize_slot(slot, "length", false, false, {});
                            break;
                        }
                    }
                    if (!active_[static_cast<size_t>(slot)]) continue;
                    if (s.pending_out_q.empty()) scheduler_.resume_slot(slot);
                    if (s.mailbox->full()) scheduler_.pause_slot(slot);
                }
            } else if (!s.pending_out_q.empty()) {
                if (s.mailbox->can_resume()) {
                    while (!s.pending_out_q.empty() && !s.mailbox->full()) {
                        PendingOut& po = s.pending_out_q.front();
                        if (!s.mailbox->try_push(po.token_id, po.logprob)) break;
                        const bool fin_now = po.finish_after;
                        s.pending_out_q.pop_front();
                        s.emitted += 1;
                        progress = true;
                        if (fin_now) {
                            finalize_slot(slot, "length", false, false, {});
                            break;
                        }
                    }
                    if (!active_[static_cast<size_t>(slot)]) continue;
                    if (s.pending_out_q.empty()) scheduler_.resume_slot(slot);
                    if (s.mailbox->full()) scheduler_.pause_slot(slot);
                }
            } else if (scheduler_.slot_phase(slot) == HeteroBatchScheduler::Phase::Decoding) {
                if (s.mailbox->full()) {
                    scheduler_.pause_slot(slot);
                    progress = true;
                }
            } else if (scheduler_.slot_phase(slot) == HeteroBatchScheduler::Phase::Paused) {
                if (s.mailbox->can_resume()) {
                    scheduler_.resume_slot(slot);
                    progress = true;
                }
            }
        }
        return progress;
    }

    bool slot_cache_enabled() const {
        if constexpr (requires { backend_.slot_prefix_enabled(); }) return backend_.slot_prefix_enabled();
        return false;
    }

    int try_slot_prefix(int slot, int shared) {
        if constexpr (requires { backend_.slot_prefix_enabled(); }) {
            ActiveSlot& s = *active_[size_t(slot)];
            const auto& ids = s.req.prompt;
            const int hit = backend_.restore_longest_prefix_into_slot(slot, ids.data(), int(ids.size()) - 1, shared);
            if (hit) {
                s.mailbox->cached_tokens.store(hit);
                s.cow_prefix_hit = hit;
                if (sieve_ghost_.enabled() && hit > 256) {
                    const uint64_t rkey = w154b::hash_prefix_key(ids.data(), static_cast<size_t>(hit));
                    (void)sieve_ghost_.on_prefix_access(rkey, static_cast<uint64_t>(hit));
                }
            }
            if (s.req.live_monitor && s.req.live_turn_seq)
                s.req.live_monitor->mark_prefill_base(s.req.live_turn_seq, hit, 0, true);
            return hit;
        }
        return 0;
    }

    void prefill_range(int slot, int start, int end) {
        const auto* ids = active_[size_t(slot)]->req.prompt.data();
        if constexpr (requires { backend_.slot_prefix_enabled(); }) {
            if (slot_cache_enabled()) {
                // Capture recurrent state before running any unaligned tail.
                const int aligned = end - end % 256;
                if (aligned > start) {
                    backend_.prefill_slot_range(slot, ids, start, aligned);
                    backend_.checkpoint_slot_prefix(slot, ids, aligned, start);
                    start = aligned;
                }
            }
        }
        if (start < end) backend_.prefill_slot_range(slot, ids, start, end);
    }

    bool process_one_prefill() {
        int slot = -1;
        if (cow_fsm_active()) {
            // WAVE-145-B: let unregistered prefilling siblings register and try an exact-cursor
            // attach at the first sealed boundary before SRPT drives the shortest slot to Decoding.
            int best_rem = std::numeric_limits<int>::max();
            for (int i = 0; i < opt_.max_slots; ++i) {
                if (scheduler_.slot_phase(i) != HeteroBatchScheduler::Phase::Prefilling) continue;
                const auto& cand = active_[static_cast<size_t>(i)];
                if (!cand || cand->prefill.total != 0) continue;
                const int rem = scheduler_.remaining_prefill(i);
                if (rem > 0 && rem < best_rem) {
                    best_rem = rem;
                    slot = i;
                }
            }
        }
        if (slot < 0) slot = scheduler_.next_prefill_slot();
        if (slot < 0) return false;
        auto& ptr = active_[static_cast<size_t>(slot)];
        if (!ptr) {
            scheduler_.finish_slot(slot);
            refresh_active_count();
            return true;
        }
        ActiveSlot& s = *ptr;
        if (s.mailbox->abort_requested() || s.mailbox->stop_requested() ||
            stop_.load(std::memory_order_acquire)) {
            finalize_slot(slot, "stop",
                          stop_.load(std::memory_order_acquire) || s.mailbox->abort_requested(),
                          false, "cancelled before prefill");
            return true;
        }
        const int n = static_cast<int>(s.req.prompt.size());
        const int cap = backend_.slot_cap();
        if (n < 2 || (cap > 0 && n - 1 > cap)) {
            finalize_slot(slot, "stop", true, false, "prompt invalid for slot prefill");
            return true;
        }
        auto& p = s.prefill;
        if (!p.total) {
            s.prefill_start_tp = Clock::now();
            if (s.req.live_monitor && s.req.live_turn_seq > 0)
                s.req.live_monitor->mark_prefill_base(s.req.live_turn_seq, 0);
        }
        select_prefill_lora(s); // W110-C: prefill this slot under its own cartridge
        try {
            if constexpr (requires { backend_.slot_prefill_resumable(); }) {
                if (opt_.prefill_superbatch || opt_.interleave_tokens) {
                    const auto* ids = s.req.prompt.data();
                    const bool cache = slot_cache_enabled();
                    if (!p.total) {
                        p.total = n - 1;
                        p.turbo = opt_.prefill_superbatch;
                        p.skip = w124::skip_v4(s.req.effort_plan.effective_effort == "none",
                                               s.persistent_enabled || s.req.params.persistent_mode);
                        if constexpr (requires { backend_.slot_prefill_v4_tail_tokens(); })
                            p.v4_tail = backend_.slot_prefill_v4_tail_tokens();
                        if (p.turbo) notify_slot_v4_skip(slot, p.skip);
                        if (cache && p.aligned() > 0) {
                            if constexpr (requires {
                                backend_.restore_longest_prefix_into_slot(slot, ids, p.total, 0, p.cache_tag(), p.aligned());
                            }) {
                                p.restored = p.cursor = backend_.restore_longest_prefix_into_slot(
                                    slot, ids, p.total, 0, p.cache_tag(), p.aligned());
                            } else {
                                p.restored = p.cursor = backend_.restore_longest_prefix_into_slot(
                                    slot, ids, p.total, 0, p.cache_tag());
                            }
                            if (p.restored) {
                                s.mailbox->cached_tokens.store(p.restored);
                                s.cow_prefix_hit = p.restored;
                                if (sieve_ghost_.enabled() && p.restored > 256) {
                                    const uint64_t rkey = w154b::hash_prefix_key(ids, static_cast<size_t>(p.restored));
                                    (void)sieve_ghost_.on_prefix_access(rkey, static_cast<uint64_t>(p.restored));
                                }
                                if (s.req.live_monitor && s.req.live_turn_seq)
                                    s.req.live_monitor->mark_prefill_base(s.req.live_turn_seq, p.restored, 0, true);
                            }
                        }
                        // WAVE-145-B (N96-H41A, default OFF): register with the guarded CoW FSM and
                        // attach to the longest SEALED_RO / SHARED chain of a still-prefilling sibling
                        // whose cursor sits exactly on the boundary (bit-exact fork, 0 RAW / 0 UAF).
                        if (cow_fsm_active()) cow_fsm_register_and_attach(slot, s, p);
                    }
                    const int budget = w124::interleave_budget(opt_.interleave_adaptive,
                        opt_.interleave_tokens && !scheduler_.decoding_slots().empty(), opt_.interleave_tokens);
                    const bool slice = budget && backend_.slot_prefill_resumable();
                    const int before = p.cursor;
                    const auto result = w124::advance(p, slice, budget,
                        [&] { return stop_.load() || s.mailbox->abort_requested() || s.mailbox->stop_requested(); },
                        [&](int start, int end) {
                            // WAVE-145-B: every slice is bracketed so blocks become SEALED_RO only after
                            // the backend covered the FULL 256-tok block (I2); an exception mid-slice
                            // drops this slot's unsealed blocks only (I4) before the slot is finalized.
                            const bool fsm = cow_fsm_active();
                            if (fsm) cow_fsm_.on_slice_begin(slot, static_cast<size_t>(start), static_cast<size_t>(end));
                            try {
                                backend_.prefill_slot_range(slot, ids, start, end, &p);
                            } catch (...) {
                                if (fsm) { cow_fsm_.on_slice_abort(slot); sync_cow_fsm_stats(); }
                                throw;
                            }
                            if (fsm) { cow_fsm_.on_slice_end(slot, static_cast<size_t>(end)); sync_cow_fsm_stats(); }
                        },
                        [&] {
                            if (cache)
                                backend_.checkpoint_slot_prefix(slot, ids, p.aligned(), p.restored,
                                                                p.cache_tag(), std::move(p.aligned_state));
                        });
                    if (slice && p.cursor > before) ++w124::stats.slices;
                    if (slice && p.cursor - before == 4096) ++w124::stats.slices4096;
                    if (result == w124::Result::Cancelled) {
                        finalize_slot(slot, "stop", stop_.load() || s.mailbox->abort_requested(),
                                      false, "cancelled during prefill");
                        return true;
                    }
                    if (result == w124::Result::Yield) {
                        ++w124::stats.yields;
                        return true;
                    }
                } else if (slot_cache_enabled()) prefill_range(slot, try_slot_prefix(slot, 0), n - 1);
                else backend_.prefill_into_slot(slot, s.req.prompt.data(), n - 1);
            } else if constexpr (requires { backend_.slot_prefix_enabled(); }) {
                if (slot_cache_enabled()) prefill_range(slot, try_slot_prefix(slot, 0), n - 1);
                else backend_.prefill_into_slot(slot, s.req.prompt.data(), n - 1);
            } else {
                backend_.prefill_into_slot(slot, s.req.prompt.data(), n - 1);
            }
        } catch (const std::exception& e) {
            backend_.record_batch_failure();
            finalize_slot(slot, "stop", true, false, e.what());
            return true;
        } catch (...) {
            backend_.record_batch_failure();
            finalize_slot(slot, "stop", true, false, "prefill_into_slot failed");
            return true;
        }
        const auto now = Clock::now();
        s.prefill_ms = ms_between(s.prefill_start_tp, now);
        s.prefill_done = true;
        s.decode_start_tp = now;
        s.decode_clock_started = false; // Wave-115 P0: clock starts at this slot's first decode step
        s.suffix_len = n - 1;
        // W110-C: isolated-DIG slots keep the prefill-populated MTP ring -> cursor = count - 1
        // (draft_mtp_batch then attends the prompt's MTP rows; 0 made every draft context-free).
        s.mtp_suffix_len = hf::nemochonk::w110c::post_prefill_mtp_suffix_len(slot_mtp_ring_active(), n);
        s.bmtp_live = slot_bmtp_allowed(s) && opt_.b4_studio_turbo && (backend_bmtp_max_k() > 0);
        s.pending_input = s.req.prompt.back();
        // Zero-think request that entered in [THINK]: immediately queue close sequence.
        if (s.think_enabled && s.in_think && s.think_limit == 0 && !s.think_close_toks.empty()) {
            s.force_toks = s.think_close_toks;
            s.force_pos = 0;
        }
        backend_.set_batch_slot_phase(slot, s.in_think ? 1u : 2u);
        notify_slot_decensor_think(slot, s.in_think);
        notify_slot_v4_skip(
            slot,
            !s.persistent_enabled && !s.req.params.persistent_mode &&
                (s.req.effort_plan.effective_effort == "none"));
        if (s.req.live_monitor && s.req.live_turn_seq > 0) {
            s.req.live_monitor->mark_prefill_done(
                s.req.live_turn_seq, s.cow_prefix_hit, s.prefill_ms, s.in_think, slot_cache_enabled());
        }
        scheduler_.complete_prefill(slot);
        scheduler_.mark_decoding(slot);
        // WAVE-145-B: the slot's live GDP-H3 state now advances with decode -> no longer an attach
        // source (its sealed blocks stay alive as shared ancestors until finalize_slot()).
        if (cow_fsm_active()) {
            cow_fsm_.on_prefill_complete(slot);
            sync_cow_fsm_stats();
        }
        return true;
    }

    // Wave-97 T4: shared CoW prefix-tree prefill for B in [2..4] queued Prefilling slots.
    // Falls back cleanly (returns false) when <2 slots are queued, backend lacks range/copy API,
    // or prompts share <1 full block (256 tokens).
    bool process_prefill_batch_cow() {
        if (!opt_.batch_shared_cow_prefix) return false;
        if constexpr (!requires(Backend& be, int s, const int64_t* t, int a, int b) {
                be.prefill_slot_range(s, t, a, b);
                be.copy_slot_prefix_from(s, s, a);
            }) {
            return false;
        } else {
            const int cap = backend_.slot_cap();
            std::vector<int> cand_slots;
            cand_slots.reserve(batch_cow::kMaxBatchSlots);
            for (int i = 0; i < opt_.max_slots && cand_slots.size() < batch_cow::kMaxBatchSlots; ++i) {
                if (scheduler_.slot_phase(i) != HeteroBatchScheduler::Phase::Prefilling) continue;
                auto& ptr = active_[static_cast<size_t>(i)];
                if (!ptr) {
                    scheduler_.finish_slot(i);
                    refresh_active_count();
                    continue;
                }
                ActiveSlot& s = *ptr;
                if (s.mailbox->abort_requested() || s.mailbox->stop_requested() ||
                    stop_.load(std::memory_order_acquire)) {
                    finalize_slot(i, "stop",
                                  stop_.load(std::memory_order_acquire) || s.mailbox->abort_requested(),
                                  false, "cancelled before prefill");
                    continue;
                }
                const int n = static_cast<int>(s.req.prompt.size());
                if (n < 2 || (cap > 0 && n - 1 > cap)) {
                    finalize_slot(i, "stop", true, false, "prompt invalid for slot prefill");
                    continue;
                }
                // Above the configured partition, keep the extended admission cap
                // but start from fresh slot state in process_one_prefill().
                if (opt_.batch_hugepage_and_unlock && opt_.cow_prefill_limit > 0 &&
                    n - 1 > opt_.cow_prefill_limit) continue;
                cand_slots.push_back(i);
            }
            if (cand_slots.size() < batch_cow::kMinBatchSlots) return false;
            // A token-only CoW tree cannot fork across different adapter identities.
            if (slot_cache_enabled()) {
                const auto& adapter = active_[size_t(cand_slots.front())]->lora_adapter;
                for (int slot : cand_slots)
                    if (active_[size_t(slot)]->lora_adapter != adapter) return false;
            }

            std::vector<const int64_t*> p_ptrs;
            std::vector<size_t> p_lens;
            p_ptrs.reserve(cand_slots.size());
            p_lens.reserve(cand_slots.size());
            for (int slot : cand_slots) {
                const auto& pr = active_[static_cast<size_t>(slot)]->req.prompt;
                p_ptrs.push_back(pr.data());
                p_lens.push_back(pr.size() - 1u);
            }
            auto plan = cow_tree_.build_and_plan(
                cand_slots.data(), p_ptrs.data(), p_lens.data(), cand_slots.size());
            sync_cow_stats();
            if (!plan.active) {
                for (int slot : cand_slots) cow_tree_.release_slot(slot);
                sync_cow_stats();
                return false;
            }
            cow_plans_built_.fetch_add(1, std::memory_order_relaxed);

            const auto t0 = Clock::now();
            for (int slot : cand_slots) {
                ActiveSlot& cs = *active_[static_cast<size_t>(slot)];
                cs.prefill_start_tp = t0;
                if (cs.req.live_monitor && cs.req.live_turn_seq > 0) {
                    cs.req.live_monitor->mark_prefill_base(cs.req.live_turn_seq, 0);
                }
            }
            if (!cand_slots.empty()) {
                select_prefill_lora(*active_[static_cast<size_t>(cand_slots.front())]);
            }
            if (slot_cache_enabled()) {
                // Remove deeper hits before any fork can overwrite their GDP.
                // Replan the remaining slots, including when the old representative hit.
                std::vector<int> cold;
                for (const auto& table : plan.slot_tables) {
                    const int slot = table.slot_id;
                    select_prefill_lora(*active_[size_t(slot)]);
                    if (!try_slot_prefix(slot, int(table.total_shared_tokens))) cold.push_back(slot);
                }
                if (cold.size() != cand_slots.size()) {
                    for (int slot : cand_slots) cow_tree_.release_slot(slot);
                    plan = {};
                    if (cold.size() >= batch_cow::kMinBatchSlots) {
                        p_ptrs.clear();
                        p_lens.clear();
                        for (int slot : cold) {
                            const auto& ids = active_[size_t(slot)]->req.prompt;
                            p_ptrs.push_back(ids.data());
                            p_lens.push_back(ids.size() - 1);
                        }
                        plan = cow_tree_.build_and_plan(cold.data(), p_ptrs.data(), p_lens.data(), cold.size());
                    }
                    if (!plan.active) plan = {};
                    for (int slot : cand_slots) {
                        const auto& s = *active_[size_t(slot)];
                        if (plan.active && !s.cow_prefix_hit) continue;
                        batch_cow::BatchCowPrefixStep suffix{};
                        suffix.kind = batch_cow::BatchCowPrefixStep::Kind::PrefillUniqueSuffix;
                        suffix.slot_id = slot;
                        suffix.start_tok = s.cow_prefix_hit;
                        suffix.end_tok = s.req.prompt.size() - 1;
                        plan.unique_prefill_tokens += suffix.end_tok - suffix.start_tok;
                        plan.steps.push_back(std::move(suffix));
                    }
                    sync_cow_stats();
                }
            }
            cow_shared_tokens_saved_.fetch_add(plan.shared_tokens_saved, std::memory_order_relaxed);
            cow_prefill_tokens_executed_.fetch_add(plan.unique_prefill_tokens, std::memory_order_relaxed);
            std::unordered_map<int, std::string> fail_err;
            auto is_failed = [&](int slot) -> bool {
                return fail_err.find(slot) != fail_err.end();
            };

            for (const auto& step : plan.steps) {
                if (stop_.load(std::memory_order_acquire)) {
                    for (int slot : cand_slots) {
                        if (!is_failed(slot)) fail_err[slot] = "cancelled during shared prefill";
                    }
                    break;
                }
                if (slot_cache_enabled()) select_prefill_lora(*active_[size_t(step.slot_id)]);
                if (step.kind == batch_cow::BatchCowPrefixStep::Kind::PrefillSharedRoot ||
                    step.kind == batch_cow::BatchCowPrefixStep::Kind::PrefillSharedBranch) {
                    if (is_failed(step.slot_id)) {
                        for (int fs : step.fanout_slots) {
                            if (!is_failed(fs)) fail_err[fs] = "ancestor shared prefill failed";
                        }
                        continue;
                    }
                    try {
                        prefill_range(step.slot_id, static_cast<int>(step.start_tok), static_cast<int>(step.end_tok));
                    } catch (const std::exception& e) {
                        backend_.record_batch_failure();
                        for (int fs : step.fanout_slots) fail_err[fs] = e.what();
                    } catch (...) {
                        backend_.record_batch_failure();
                        for (int fs : step.fanout_slots) fail_err[fs] = "shared prefill failed";
                    }
                } else if (step.kind == batch_cow::BatchCowPrefixStep::Kind::ForkSlotAlias) {
                    if (is_failed(step.slot_id) || is_failed(step.src_slot_id)) {
                        if (!is_failed(step.slot_id)) fail_err[step.slot_id] = "fork source slot failed";
                        continue;
                    }
                    try {
                        backend_.copy_slot_prefix_from(
                            step.src_slot_id, step.slot_id, static_cast<int>(step.end_tok));
                        ActiveSlot& fs = *active_[static_cast<size_t>(step.slot_id)];
                        fs.cow_prefix_hit = static_cast<size_t>(step.end_tok);
                        if (fs.req.live_monitor && fs.req.live_turn_seq > 0) {
                            fs.req.live_monitor->update_prefill_progress(
                                fs.req.live_turn_seq, 0,
                                fs.req.prompt.size() > static_cast<size_t>(step.end_tok)
                                    ? (fs.req.prompt.size() - 1u - static_cast<size_t>(step.end_tok))
                                    : 0u,
                                fs.cow_prefix_hit, /*update_prefix_hit=*/true);
                        }
                    } catch (const std::exception& e) {
                        backend_.record_batch_failure();
                        fail_err[step.slot_id] = e.what();
                    } catch (...) {
                        backend_.record_batch_failure();
                        fail_err[step.slot_id] = "copy_slot_prefix_from failed";
                    }
                } else {
                    if (is_failed(step.slot_id)) continue;
                    try {
                        prefill_range(step.slot_id, static_cast<int>(step.start_tok), static_cast<int>(step.end_tok));
                        ActiveSlot& fs = *active_[static_cast<size_t>(step.slot_id)];
                        if (fs.req.live_monitor && fs.req.live_turn_seq > 0) {
                            fs.req.live_monitor->update_prefill_progress(
                                fs.req.live_turn_seq, step.end_tok - fs.cow_prefix_hit,
                                fs.req.prompt.size() - 1u - fs.cow_prefix_hit);
                        }
                    } catch (const std::exception& e) {
                        backend_.record_batch_failure();
                        fail_err[step.slot_id] = e.what();
                    } catch (...) {
                        backend_.record_batch_failure();
                        fail_err[step.slot_id] = "suffix prefill failed";
                    }
                }
            }

            const auto now = Clock::now();
            for (int slot : cand_slots) {
                auto it = fail_err.find(slot);
                if (it != fail_err.end()) {
                    finalize_slot(slot, "stop", true, false, it->second.c_str());
                    continue;
                }
                ActiveSlot& s = *active_[static_cast<size_t>(slot)];
                const int n = static_cast<int>(s.req.prompt.size());
                s.prefill_ms = ms_between(s.prefill_start_tp, now);
                s.prefill_done = true;
                s.decode_start_tp = now;
                s.decode_clock_started = false; // Wave-115 P0: clock starts at this slot's first decode step
                s.suffix_len = n - 1;
                s.mtp_suffix_len = hf::nemochonk::w110c::post_prefill_mtp_suffix_len(slot_mtp_ring_active(), n);
                s.bmtp_live = slot_bmtp_allowed(s) && opt_.b4_studio_turbo && (backend_bmtp_max_k() > 0);
                s.pending_input = s.req.prompt.back();
                if (s.think_enabled && s.in_think && s.think_limit == 0 && !s.think_close_toks.empty()) {
                    s.force_toks = s.think_close_toks;
                    s.force_pos = 0;
                }
                backend_.set_batch_slot_phase(slot, s.in_think ? 1u : 2u);
                notify_slot_decensor_think(slot, s.in_think);
                notify_slot_v4_skip(
                    slot,
                    !s.persistent_enabled && !s.req.params.persistent_mode &&
                        (s.req.effort_plan.effective_effort == "none"));
                if (s.req.live_monitor && s.req.live_turn_seq > 0) {
                    s.req.live_monitor->mark_prefill_done(
                        s.req.live_turn_seq, s.cow_prefix_hit, s.prefill_ms, s.in_think, slot_cache_enabled());
                }
                scheduler_.complete_prefill(slot);
                scheduler_.mark_decoding(slot);
            }
            return true;
        }
    }

    void notify_slot_decensor_think(int slot, bool in_think) noexcept {
        if constexpr (requires { backend_.set_batch_slot_decensor_think(slot, in_think); }) {
            backend_.set_batch_slot_decensor_think(slot, in_think);
        } else {
            (void)slot;
            (void)in_think;
        }
    }

    void notify_slot_v4_skip(int slot, bool skip) noexcept {
        if constexpr (requires { backend_.set_batch_slot_v4_skip(slot, skip); }) {
            backend_.set_batch_slot_v4_skip(slot, skip);
        } else {
            (void)slot;
            (void)skip;
        }
    }

    constexpr bool backend_supports_batch_slot_stop_tok() const noexcept {
        return requires(Backend& be, int sl, int32_t st) { be.set_batch_slot_stop_tok(sl, st); };
    }

    void notify_slot_stop_tok(int slot, int32_t stop_tok) noexcept {
        if constexpr (requires { backend_.set_batch_slot_stop_tok(slot, stop_tok); }) {
            backend_.set_batch_slot_stop_tok(slot, stop_tok);
        } else {
            (void)slot;
            (void)stop_tok;
        }
    }

    bool slot_bmtp_allowed(const ActiveSlot& s) const noexcept {
        if (!s.persistent_enabled) return true;
        return b4_persistent_bmtp_gate_active(
                   opt_.studio_mode, opt_.b4_studio_turbo,
                   opt_.b4_persistent_batch, opt_.b4_persistent_bmtp) &&
               backend_supports_batch_slot_stop_tok() &&
               s.think_close_id >= 0;
    }

    // W110-C: isolated-DIG per-slot MTP ring mode (engine routes the prefill populate into the
    // slot slice; the runner seeds mtp_suffix_len at the prompt tail instead of 0).
    bool slot_mtp_ring_active() const noexcept {
        if constexpr (requires { backend_.batch_mtp_slot_ring_active(); }) {
            return backend_.batch_mtp_slot_ring_active();
        } else {
            return false;
        }
    }
    // W110-C / W111-A / W112-A (P0 #2): mixed resident cohorts prefill each slot under its own
    // cartridge (0 us pointer swap); shared-LoRA cohorts also perform 0 us hot-pool swap OR unload
    // to Base "" on idle transitions (slot3b -> "", slot3b -> slot3a, "" -> slot3a)!
    void select_prefill_lora(const ActiveSlot& s) {
        const bool shared_swap = (opt_.b4_allow_shared_lora || opt_.batch_hugepage_and_unlock);
        if (!opt_.mixed_resident_lora && !shared_swap) return;
        if constexpr (requires { backend_.set_active_lora(std::string_view{}); }) {
            backend_.set_active_lora(s.lora_adapter);
        }
    }
    // W110-C / W112-A (P0 #1): per-step resident-LoRA selection.
    // Homogeneous cohorts (all active slots share identical lora_adapter) NEVER toggle to "" during
    // [THINK] because GPU per-row lora_phase gating already zeros [THINK] deltas without a stream
    // sync or HIP graph variant thrash (fixes Run 2 b4_2x_max_2x_pers_slot3a 274.9 -> 250.9 drop).
    // Mixed cohorts park any slot whose rows would receive a foreign adapter, then activate the kept one.
    std::vector<int> apply_step_lora_policy(const std::vector<int>& dec) {
        if (!opt_.mixed_resident_lora || dec.empty()) return dec;
        if constexpr (!requires { backend_.lora_phase_applies(std::string_view{}, int{}); } ||
                      !requires { backend_.lora_gate_mask(std::string_view{}); } ||
                      !requires { backend_.set_active_lora(std::string_view{}); }) {
            return dec;
        } else {
            std::array<std::string_view, HeteroBatchScheduler::kMaxSlots> adapters{};
            const int n_dec = static_cast<int>(std::min(dec.size(), adapters.size()));
            for (int b = 0; b < n_dec; ++b) {
                adapters[static_cast<size_t>(b)] = active_[static_cast<size_t>(dec[static_cast<size_t>(b)])]->lora_adapter;
            }
            if (static_cast<size_t>(n_dec) == dec.size() &&
                hf::nemochonk::w111::b4_cohort_is_homogeneous_adapter(adapters.data(), n_dec)) {
                backend_.set_active_lora(adapters[0]);
                return dec;
            }
            std::vector<hf::nemochonk::w110c::SlotLoraStep> step(dec.size());
            std::vector<uint8_t> park(dec.size(), 0u);
            for (size_t b = 0; b < dec.size(); ++b) {
                const ActiveSlot& s = *active_[static_cast<size_t>(dec[b])];
                const int phase = s.in_think ? 1 : (s.prefill_done ? 2 : 0);
                step[b].slot = dec[b];
                step[b].phase = phase;
                step[b].lora_idx = s.lora_idx;
                step[b].gate_mask = backend_.lora_gate_mask(s.lora_adapter);
                step[b].applies = backend_.lora_phase_applies(s.lora_adapter, phase);
            }
            const auto choice = hf::nemochonk::w110c::choose_step_lora_adapter(
                step.data(), static_cast<int>(dec.size()), park.data());
            if constexpr (requires { backend_.begin_row_lora(dec.data(), dec.data(), 0, 0); }) {
                if (dec.size() <= 4) {
                    int ids[4]{};
                    for (size_t b = 0; b < dec.size(); ++b) ids[b] = step[b].lora_idx;
                    if (backend_.begin_row_lora(dec.data(), ids, int(dec.size()),
                            int(std::count(park.begin(), park.end(), uint8_t{1})))) return dec;
                }
            }
            // Adapter to activate: the kept applying slot's cassette, else Base.
            std::string chosen;
            if (choice.distinct > 0) {
                for (size_t b = 0; b < dec.size() && chosen.empty(); ++b) {
                    if (step[b].applies && step[b].lora_idx == choice.chosen_idx) {
                        chosen = active_[static_cast<size_t>(dec[b])]->lora_adapter;
                    }
                }
            }
            backend_.set_active_lora(chosen);
            if (!choice.park_any) return dec;
            std::vector<int> kept;
            kept.reserve(dec.size());
            for (size_t b = 0; b < dec.size(); ++b) {
                if (!park[b]) kept.push_back(dec[b]);
            }
            return kept;
        }
    }
    // Wave-112 Track A (P0 #4): under engine lease with 0 active slots, ensure Hot-VRAM is armed
    // BEFORE admitting/prefilling any batch cohort (prevents HTTP 500 when a preceding solo >131K
    // turn spilled Hot-VRAM while short B=4 requests were waiting for the engine lease).
    bool ensure_hot_vram_ready_for_fresh_cohort() {
        if constexpr (!requires(Backend& be, size_t n) {
                { be.ensure_hot_vram_ready_for_batch_cohort(n) } -> std::convertible_to<bool>;
            }) {
            return true;
        } else {
            size_t max_needed = 2u;
            for (const auto& kv : jobs_) {
                max_needed = std::max(max_needed, kv.second.req.prompt.size() + 1u);
            }
            bool ready = false;
            try {
                ready = backend_.ensure_hot_vram_ready_for_batch_cohort(max_needed);
            } catch (...) {
                ready = false;
            }
            if (ready) return true;
            // Fail closed to solo (NEVER throw HTTP 500 out of prefill_into_slot!).
            for (auto& kv : jobs_) {
                Pending& job = kv.second;
                if (job.mailbox) {
                    finish_unadmitted_mailbox(job.mailbox, false, false, nullptr,
                                              job.coalesce_wait_ms, job.lora_cohort_counted, true,
                                              "hot_vram_not_ready",
                                              job.coalesce_window_wait_ms);
                } else if (job.lora_cohort_counted) {
                    std::lock_guard<std::mutex> lk(mu_);
                    lora_cohort_guard_.release_one();
                }
            }
            jobs_.clear();
            scheduler_.reset();
            publish_waiting_jobs();
            return false;
        }
    }
    bool prefilling_slots_homogeneous_lora() const noexcept {
        std::array<std::string_view, HeteroBatchScheduler::kMaxSlots> adapters{};
        int n = 0;
        for (int i = 0; i < opt_.max_slots && n < static_cast<int>(adapters.size()); ++i) {
            if (scheduler_.slot_phase(i) != HeteroBatchScheduler::Phase::Prefilling) continue;
            if (!active_[static_cast<size_t>(i)]) continue;
            adapters[static_cast<size_t>(n++)] = active_[static_cast<size_t>(i)]->lora_adapter;
        }
        return hf::nemochonk::w111::b4_cohort_is_homogeneous_adapter(adapters.data(), n);
    }
    // W110-C: a spilled hot tier is re-armed once the runner drains (lease held, 0 active slots).
    void rearm_hot_vram_on_drain() {
        if (!opt_.rearm_hot_vram_on_drain) return;
        if constexpr (requires { backend_.rearm_hot_vram_for_idle_batch(); }) {
            backend_.rearm_hot_vram_for_idle_batch();
        }
    }

    // W136-D: CONTRACT_13 conformal joint think-stopper helpers (default OFF).
    static double w136d_conformal_repeat_rate(ActiveSlot& s, int64_t tok) noexcept {
        // Deterministic self-repeat proxy: 1.0 if tok appeared in the recent 32-token
        // think window, else 0.0. The stopper's own ring window averages this into a rate.
        constexpr uint8_t kW = 32;
        double seen = 0.0;
        const uint8_t n = s.conformal_think_recent_len;
        for (uint8_t i = 0; i < n; ++i) {
            if (s.conformal_think_recent_tokens[static_cast<size_t>(i)] == tok) {
                seen = 1.0;
                break;
            }
        }
        if (n < kW) {
            s.conformal_think_recent_tokens[static_cast<size_t>(n)] = tok;
            s.conformal_think_recent_len = static_cast<uint8_t>(n + 1u);
        } else {
            const uint8_t pos = static_cast<uint8_t>(s.conformal_think_recent_pos % kW);
            s.conformal_think_recent_tokens[static_cast<size_t>(pos)] = tok;
            s.conformal_think_recent_pos = static_cast<uint8_t>((static_cast<uint16_t>(pos) + 1u) % kW);
        }
        return seen;
    }

    static double w136d_entropy_bits_from_top1(float top1_p) noexcept {
        if (!(top1_p > 0.0f) || std::isnan(top1_p) || std::isinf(top1_p)) return 10.0;
        const double p = static_cast<double>(std::min(1.0f, top1_p));
        if (p <= 0.0) return 10.0;
        const double h = -std::log2(p); // H_min in bits
        return std::isfinite(h) ? h : 10.0;
    }

    void w136d_conformal_feed_step(ActiveSlot& s, int64_t tok, double entropy_bits,
                                   double draft_accept_alpha) noexcept {
        if (!s.conformal_think_stop_enabled || !s.in_think) return;
        const double repeat_rate = w136d_conformal_repeat_rate(s, tok);
        const auto sr = s.conformal_think_stopper.step(entropy_bits, draft_accept_alpha, repeat_rate,
                                                       s.conformal_think_hard_tier);
        if (!sr.ok) return;
        // Soft bias ramp: map [0,1] bias to a strong additive logit on </think>.
        s.conformal_think_close_boost = sr.decision.close_think_logit_bias * 10.0;
        const bool ramp_started_now = sr.decision.trigger_ramp &&
                                      (s.conformal_think_stopper.ramp_step() == 1);
        if (ramp_started_now) {
            nemochonk::w136d::telemetry().ramps.fetch_add(1u, std::memory_order_relaxed);
            if (sr.decision.stop_reason == nemochonk::w136d::StopReason::LoopDetected) {
                nemochonk::w136d::telemetry().loop_catches.fetch_add(1u, std::memory_order_relaxed);
            } else if (sr.decision.stop_reason == nemochonk::w136d::StopReason::JointConverged) {
                nemochonk::w136d::telemetry().convergences.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if (sr.decision.force_close) {
            s.conformal_think_force_close_pending = true;
        }
    }

    bool observe_slot_think_token(ActiveSlot& s, int64_t tok, bool is_forced) noexcept {
        s.just_closed_think = false;
        if (!s.in_think && tok != s.think_open_id && tok != s.think_close_id)
            s.answer_started = true;
        if (!s.think_enabled) return false;
        if (s.think_open_id >= 0 && tok == s.think_open_id) {
            if (!s.in_think) {
                s.quoted_close_guard.reset_context();
            } else if (s.quoted_close_guard.enabled()) {
                s.quoted_close_guard.observe_text("[THINK]");
            }
            s.in_think = true;
            return false;
        }
        if (s.think_close_id >= 0 && tok == s.think_close_id) {
            if (!is_forced && s.in_think && s.quoted_close_guard.should_suppress_close()) {
                s.quoted_close_guard.record_suppressed_close("[/THINK]");
                ++s.think_used;
                return true;
            }
            if (!is_forced && !s.in_think && s.quoted_close_guard.should_suppress_stray_close()) {
                return true;
            }
            s.just_closed_think = s.in_think || is_forced;
            s.in_think = false;
            return false;
        }
        if (s.in_think) {
            if (!is_forced) ++s.think_used;
            if (s.quoted_close_guard.enabled() && s.req.decode_tok_fn) {
                try {
                    s.quoted_close_guard.observe_text(s.req.decode_tok_fn(tok));
                } catch (...) {
                }
            }
        }
        return false;
    }

    static bool b4_is_pure_ascii_ws_piece(std::string_view piece) noexcept {
        if (piece.empty()) return false;
        for (char ch : piece) {
            if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') return false;
        }
        return true;
    }

    bool push_or_queue_slot_token(int slot, ActiveSlot& s, int64_t tok,
                                  std::shared_ptr<const TokenLogprobEntry> lp = {}) {
        if (s.splice) s.splice->append(tok);
        if (s.symbol_trie) s.symbol_trie->append(tok); // W134-E
        publish_committed_token(slot, tok); // W143-A + WAVE-145-B RCU commit (O(1), 0 allocs)
        const int queued_now = static_cast<int>(s.pending_out_q.size()) + (s.has_deferred ? 1 : 0);
        const bool fin_after = (s.emitted + queued_now + 1 >= s.max_new);
        if (s.pending_out_q.empty() && !s.has_deferred && s.mailbox->try_push(tok, lp)) {
            s.emitted += 1;
            if (s.emitted >= s.max_new) {
                finalize_slot(slot, "length", false, false, {});
                return true;
            }
            if (s.mailbox->full()) scheduler_.pause_slot(slot);
            return false;
        }
        s.pending_out_q.push_back(PendingOut{tok, std::move(lp), fin_after});
        scheduler_.pause_slot(slot);
        return false;
    }

    bool emit_held_think_close_for_slot(int slot, ActiveSlot& s, const char* disable_reason) {
        if (s.persistent_ctrl.cue_request_pending_) {
            s.persistent_ctrl.cue_request_pending_ = false;
            if (s.persistent_ctrl.cues_requested > 0) --s.persistent_ctrl.cues_requested;
        }
        if (disable_reason && disable_reason[0]) {
            s.persistent_ctrl.disable_for_turn(disable_reason);
        }
        const int64_t tc = s.think_close_id;
        s.pending_input = tc;
        s.just_closed_think = true;
        s.in_think = false;
        s.persistent_ctrl.observe_think_phase(false);
        backend_.set_batch_slot_phase(slot, 2u);
        notify_slot_decensor_think(slot, false);
        return push_or_queue_slot_token(slot, s, tc);
    }

    void build_slot_sample_params(const ActiveSlot& s,
                                  std::vector<int32_t>& pen_ids,
                                  std::vector<int32_t>& pen_counts,
                                  NemoChonkSampleParams& out_sp,
                                  bool consume_rng) noexcept {
        const NemoChonkGenParams& p = s.req.params;
        out_sp = NemoChonkSampleParams{};
        out_sp.temperature = s.greedy ? 0.0f : p.temperature;
        out_sp.top_p = s.greedy ? 1.0f : p.top_p;
        out_sp.min_p = s.greedy ? 0.0f : p.min_p;
        out_sp.top_k = s.greedy ? 0 : p.top_k;
        out_sp.repetition_penalty = p.repetition_penalty;
        out_sp.presence_penalty = p.presence_penalty;
        out_sp.frequency_penalty = p.frequency_penalty;
        uint64_t rng_copy = s.rng;
        out_sp.rng_seed = s.greedy ? 0ULL : (consume_rng ? hetero_splitmix64(const_cast<ActiveSlot&>(s).rng)
                                                         : hetero_splitmix64(rng_copy));
        pen_ids.clear();
        pen_counts.clear();
        if (!s.pen_counts.empty()) {
            pen_ids.reserve(s.pen_counts.size());
            pen_counts.reserve(s.pen_counts.size());
            for (const auto& kv : s.pen_counts) {
                pen_ids.push_back(kv.first);
                pen_counts.push_back(kv.second);
            }
            out_sp.penalty_token_ids = pen_ids.data();
            out_sp.penalty_token_counts = pen_counts.data();
            out_sp.num_penalty_tokens = static_cast<int>(pen_ids.size());
        }
        out_sp.logit_bias_ids = s.bias_ids.empty() ? nullptr : s.bias_ids.data();
        out_sp.logit_bias_vals = s.bias_vals.empty() ? nullptr : s.bias_vals.data();
        out_sp.num_logit_bias = static_cast<int>(s.bias_ids.size());
    }

    bool execute_slot_tool_peek_action(int slot, ActiveSlot& s) {
        if constexpr (!requires(Backend& be, int sl, int pos) {
                typename Backend::BatchSlotToolPeekSnap;
                be.snapshot_batch_slot_gdp(sl, pos, std::declval<typename Backend::BatchSlotToolPeekSnap&>());
                be.restore_batch_slot_gdp(sl, std::declval<typename Backend::BatchSlotToolPeekSnap&>());
                be.discard_batch_slot_gdp(std::declval<typename Backend::BatchSlotToolPeekSnap&>());
            }) {
            (void)slot;
            s.pending_persistent_cue_inject = true;
            return true;
        } else {
            const int cap = backend_.slot_cap();
            const int rem_out = s.max_new - s.emitted;
            if (s.tool_calls_id < 0 || rem_out < 2 || (cap > 0 && s.suffix_len + 2 > cap)) {
                s.pending_persistent_cue_inject = true;
                return true;
            }
            typename Backend::BatchSlotToolPeekSnap snap{};
            ++s.persistent_ctrl.tool_peek_attempts;
            if (!backend_.snapshot_batch_slot_gdp(slot, s.suffix_len, snap)) {
                // Fail closed: no snapshot means no destructive peek — inject verify cue cleanly.
                ++s.persistent_ctrl.tool_peek_fallbacks;
                s.pending_persistent_cue_inject = true;
                return true;
            }
            const uint64_t saved_rng = s.rng;
            const int V = backend_.vocab_size();
            int64_t ws_toks[kMaxPersistentToolPeekWsTokens] = {-1, -1, -1};
            bool ws_bumped[kMaxPersistentToolPeekWsTokens] = {};
            int n_ws_bumped = 0;
            auto undo_ws_pen_counts = [&]() noexcept {
                for (int j = n_ws_bumped - 1; j >= 0; --j) {
                    if (!ws_bumped[j]) continue;
                    auto it = s.pen_counts.find(static_cast<int32_t>(ws_toks[j]));
                    if (it != s.pen_counts.end()) {
                        if (it->second <= 1) s.pen_counts.erase(it);
                        else --it->second;
                    }
                    ws_bumped[j] = false;
                }
                n_ws_bumped = 0;
            };
            auto run_one_peek = [&](int64_t input_tok, int suf_len, int32_t& out_tok) -> bool {
                const int32_t sids[1] = {slot};
                const int64_t toks[1] = {input_tok};
                const int32_t slens[1] = {suf_len};
                std::vector<int32_t> pen_ids, pen_cnts;
                NemoChonkSampleParams sp{};
                build_slot_sample_params(s, pen_ids, pen_cnts, sp, /*consume_rng=*/true);
                int32_t sampled = 0;
                // Always pass &sp so per-slot logit_bias and penalties are honored identically on peek.
                backend_.forward_batch_decode(
                    sids, toks, slens, /*shared_prefix_len=*/0, /*B=*/1,
                    /*all_greedy=*/false, &sp, &sampled, /*return_logits=*/false);
                out_tok = sampled;
                return sampled >= 0;
            };
            auto commit_tool_bypass = [&](int n_advanced, int n_ws, int64_t tc_tok) {
                backend_.discard_batch_slot_gdp(snap);
                s.suffix_len += n_advanced;
                s.bmtp_live = false;
                if (s.persistent_ctrl.cue_request_pending_) {
                    s.persistent_ctrl.cue_request_pending_ = false;
                    if (s.persistent_ctrl.cues_requested > 0) --s.persistent_ctrl.cues_requested;
                }
                ++s.persistent_tool_peek_bypasses;
                ++s.persistent_ctrl.tool_peek_bypasses;
                s.persistent_ctrl.disable_for_turn("tool_call_bypass");
                s.in_think = false;
                s.persistent_ctrl.observe_think_phase(false);
                backend_.set_batch_slot_phase(slot, 2u);
                notify_slot_decensor_think(slot, false);
                if (push_or_queue_slot_token(slot, s, s.think_close_id)) return;
                for (int j = 0; j < n_ws; ++j) {
                    if (push_or_queue_slot_token(slot, s, ws_toks[j])) return;
                }
                s.pending_input = tc_tok;
                s.answer_started = true;
                if (tc_tok >= 0 && tc_tok < V) s.pen_counts[static_cast<int32_t>(tc_tok)] += 1;
                (void)push_or_queue_slot_token(slot, s, tc_tok);
            };
            auto rollback_to_cue = [&](bool count_fallback) {
                undo_ws_pen_counts();
                (void)backend_.restore_batch_slot_gdp(slot, snap);
                s.rng = saved_rng;
                if (count_fallback) ++s.persistent_ctrl.tool_peek_fallbacks;
                s.pending_persistent_cue_inject = true;
            };

            try {
                const int ctx_rem = (cap > 0) ? (cap - s.suffix_len) : (rem_out);
                const int max_ws = s.req.decode_one_fn
                    ? persistent_tool_peek_max_ws(rem_out, ctx_rem)
                    : 0;
                int64_t in_tok = s.think_close_id;
                for (int step = 0; step <= max_ws; ++step) {
                    if (step > 0 && (rem_out < step + 2 || (cap > 0 && s.suffix_len + step + 1 >= cap))) {
                        break;
                    }
                    int32_t tok = -1;
                    if (!run_one_peek(in_tok, s.suffix_len + step, tok)) {
                        rollback_to_cue(true);
                        return true;
                    }
                    if (static_cast<int64_t>(tok) == s.tool_calls_id) {
                        commit_tool_bypass(/*n_advanced=*/1 + step, /*n_ws=*/step, static_cast<int64_t>(tok));
                        return true;
                    }
                    if (step < max_ws &&
                        rem_out >= step + 3 &&
                        (cap <= 0 || s.suffix_len + step + 2 < cap) &&
                        b4_is_pure_ascii_ws_piece(s.req.decode_one_fn(static_cast<int64_t>(tok)))) {
                        ws_toks[step] = static_cast<int64_t>(tok);
                        if (tok >= 0 && tok < V) {
                            s.pen_counts[tok] += 1;
                            ws_bumped[step] = true;
                        }
                        n_ws_bumped = step + 1;
                        in_tok = static_cast<int64_t>(tok);
                        continue;
                    }
                    break;
                }
                rollback_to_cue(false);
                return true;
            } catch (const std::exception& e) {
                undo_ws_pen_counts();
                (void)backend_.restore_batch_slot_gdp(slot, snap);
                s.rng = saved_rng;
                ++s.persistent_ctrl.tool_peek_fallbacks;
                backend_.record_batch_failure();
                finalize_slot(slot, "stop", true, false, e.what());
                return true;
            } catch (...) {
                undo_ws_pen_counts();
                (void)backend_.restore_batch_slot_gdp(slot, snap);
                s.rng = saved_rng;
                ++s.persistent_ctrl.tool_peek_fallbacks;
                backend_.record_batch_failure();
                finalize_slot(slot, "stop", true, false, "persistent tool peek failed");
                return true;
            }
        }
    }

    bool execute_slot_cue_inject_action(int slot, ActiveSlot& s) {
        auto& pc = s.persistent_ctrl;
        if (s.mailbox->abort_requested() || s.mailbox->stop_requested()) {
            if (pc.cue_request_pending_) {
                pc.cue_request_pending_ = false;
                if (pc.cues_requested > 0) --pc.cues_requested;
            }
            return false;
        }
        if (!pc.active()) {
            (void)emit_held_think_close_for_slot(slot, s, nullptr);
            return true;
        }
        if (pc.deadline_exceeded(Clock::now())) {
            (void)emit_held_think_close_for_slot(slot, s, "deadline_exceeded");
            return true;
        }
        const int cue_len = static_cast<int>(pc.cue_ids.size());
        const int rem_out = s.max_new - s.emitted;
        const int emit_n = std::min(cue_len, rem_out);
        const int cap = backend_.slot_cap();
        if (emit_n <= 0 || (cap > 0 && s.suffix_len + emit_n > cap)) {
            (void)emit_held_think_close_for_slot(slot, s, "headroom");
            return true;
        }
        if constexpr (!requires(Backend& be, int sl, int pos, const int64_t* t, int c) {
                be.append_tokens_to_slot(sl, pos, t, c);
            }) {
            if (emit_n >= 2) {
                (void)emit_held_think_close_for_slot(slot, s, "no_slot_append");
                return true;
            }
        }
        if (!pc.cue_request_pending_) ++pc.cues_requested;
        pc.cue_request_pending_ = false;
        ++pc.cues_started;
        if (!pc.continuous) --pc.passes_remaining;
        ++pc.passes_used;
        pc.record_current_segment_digest();
        pc.think_tail.clear();
        pc.since_last_cue_chars = 0;
        s.last_think_piece.clear();
        if (s.quoted_close_guard.enabled()) {
            s.quoted_close_guard.observe_text(pc.cue_text);
        }

        struct CueFlagGuard {
            bool& flag;
            ~CueFlagGuard() noexcept { flag = false; }
        } guard{pc.in_cue_injection};
        pc.in_cue_injection = true;

        if (emit_n >= 2) {
            if constexpr (requires(Backend& be, int sl, int pos, const int64_t* t, int c) {
                    be.append_tokens_to_slot(sl, pos, t, c);
                }) {
                try {
                    backend_.append_tokens_to_slot(
                        slot, s.suffix_len, pc.cue_ids.data(), emit_n - 1);
                } catch (const std::exception& e) {
                    ++pc.cues_interrupted;
                    backend_.record_batch_failure();
                    finalize_slot(slot, "stop", true, false, e.what());
                    return true;
                } catch (...) {
                    ++pc.cues_interrupted;
                    backend_.record_batch_failure();
                    finalize_slot(slot, "stop", true, false, "append_tokens_to_slot failed");
                    return true;
                }
                s.suffix_len += (emit_n - 1);
                s.bmtp_live = false;
            }
        }
        for (int i = 0; i < emit_n; ++i) {
            if (push_or_queue_slot_token(slot, s, pc.cue_ids[static_cast<size_t>(i)])) {
                if (i + 1 < cue_len) ++pc.cues_interrupted;
                else ++pc.cues_completed;
                return true;
            }
        }
        s.pending_input = pc.cue_ids[static_cast<size_t>(emit_n - 1)];
        if (emit_n < cue_len) {
            ++pc.cues_interrupted;
        } else {
            ++pc.cues_completed;
        }
        return true;
    }

    bool execute_slot_clock_inject_action(int slot, ActiveSlot& s) {
        if (!s.in_think || !s.req.encode_fn || s.persistent_ctrl.disabled_for_turn) return false;
        if constexpr (!requires(Backend& be, int sl, int pos, const int64_t* t, int c) {
                be.append_tokens_to_slot(sl, pos, t, c);
            }) {
            (void)slot;
            return false;
        } else {
            const std::string rem_text = s.persistent_ctrl.consume_clock_reminder_text();
            std::vector<int64_t> rem_ids = s.req.encode_fn(rem_text);
            if (rem_ids.empty()) return false;
            const int r = static_cast<int>(rem_ids.size());
            const int cap = backend_.slot_cap();
            if (s.emitted + r > s.max_new || (cap > 0 && s.suffix_len + r + 1 >= cap)) {
                return false;
            }
            // Keep KV_IDs == Prompt + ConfirmedEmittedIDs: append [pending_input, rem_ids[0..r-2]]
            // and leave rem_ids[r-1] as pending_input for the next B=4 decode step.
            std::vector<int64_t> chunk;
            chunk.reserve(static_cast<size_t>(r));
            chunk.push_back(s.pending_input);
            for (int i = 0; i < r - 1; ++i) {
                chunk.push_back(rem_ids[static_cast<size_t>(i)]);
            }
            struct CueFlagGuard {
                bool& flag;
                ~CueFlagGuard() noexcept { flag = false; }
            } guard{s.persistent_ctrl.in_cue_injection};
            s.persistent_ctrl.in_cue_injection = true;
            try {
                backend_.append_tokens_to_slot(slot, s.suffix_len, chunk.data(), r);
            } catch (const std::exception& e) {
                backend_.record_batch_failure();
                finalize_slot(slot, "stop", true, false, e.what());
                return true;
            } catch (...) {
                backend_.record_batch_failure();
                finalize_slot(slot, "stop", true, false, "clock append_tokens_to_slot failed");
                return true;
            }
            s.suffix_len += r;
            s.bmtp_live = false;
            s.last_think_piece.clear();
            if (s.quoted_close_guard.enabled()) {
                s.quoted_close_guard.observe_text(rem_text);
            }
            for (int i = 0; i < r; ++i) {
                if (push_or_queue_slot_token(slot, s, rem_ids[static_cast<size_t>(i)])) return true;
            }
            s.pending_input = rem_ids.back();
            return true;
        }
    }

    bool process_persistent_slot_actions() {
        if (!b4_persistent_batch_gate_active(
                opt_.studio_mode, opt_.b4_studio_turbo, opt_.b4_persistent_batch)) {
            return false;
        }
        bool progress = false;
        for (int slot = 0; slot < HeteroBatchScheduler::kMaxSlots; ++slot) {
            auto& ptr = active_[static_cast<size_t>(slot)];
            if (!ptr || !ptr->persistent_enabled || !ptr->prefill_done) continue;
            if (ptr->has_deferred || !ptr->pending_out_q.empty() ||
                ptr->mailbox->abort_requested() || ptr->mailbox->stop_requested()) {
                continue;
            }
            if (ptr->pending_persistent_tool_peek) {
                ptr->pending_persistent_tool_peek = false;
                if (execute_slot_tool_peek_action(slot, *ptr)) progress = true;
                if (!active_[static_cast<size_t>(slot)]) continue;
                if (active_[static_cast<size_t>(slot)]->has_deferred ||
                    !active_[static_cast<size_t>(slot)]->pending_out_q.empty()) {
                    continue;
                }
            }
            if (ptr->pending_persistent_cue_inject) {
                ptr->pending_persistent_cue_inject = false;
                if (execute_slot_cue_inject_action(slot, *ptr)) progress = true;
                continue;
            }
            if (ptr->pending_persistent_clock_inject) {
                ptr->pending_persistent_clock_inject = false;
                if (execute_slot_clock_inject_action(slot, *ptr)) progress = true;
                continue;
            }
        }
        return progress;
    }

    bool process_decode_step() {
        std::vector<int> dec = scheduler_.decoding_slots();
        size_t keep = 0;
        for (size_t i = 0; i < dec.size(); ++i) {
            const int slot = dec[i];
            auto& ptr = active_[static_cast<size_t>(slot)];
            if (!ptr) {
                scheduler_.finish_slot(slot);
                refresh_active_count();
                continue;
            }
            ActiveSlot& s = *ptr;
            if (!s.prefill_done || s.has_deferred || !s.pending_out_q.empty() ||
                s.pending_persistent_tool_peek || s.pending_persistent_cue_inject ||
                s.pending_persistent_clock_inject || s.mailbox->full() ||
                s.mailbox->abort_requested() || s.mailbox->stop_requested()) {
                if (s.mailbox->full() && !s.has_deferred && s.pending_out_q.empty()) {
                    scheduler_.pause_slot(slot);
                }
                continue;
            }
            dec[keep++] = slot;
        }
        dec.resize(keep);
        if (dec.empty()) return false;
        // Wave-86 T3: canonical ascending slot_id order collapses B! graph keys to 1.
        if (opt_.b4_studio_turbo && dec.size() > 1) {
            std::sort(dec.begin(), dec.end());
        }

        // W110-C: per-step resident-LoRA selection for mixed :answer cohorts (may park slots
        // whose rows would receive a foreign adapter for this tick).
        struct RowLoraScope {
            Backend& backend;
            ~RowLoraScope() {
                if constexpr (requires { backend.end_row_lora(); }) backend.end_row_lora();
            }
        } row_scope{backend_};
        dec = apply_step_lora_policy(dec);
        if (dec.empty()) return false;

        // Wave-115 P0 (BUG 2): a slot's decode clock starts with the first decode step it is part of,
        // never at the end of its own prefill (drained B=4 cohorts prefill all slots back-to-back first).
        {
            const auto step_wall_tp = Clock::now();
            for (const int slot : dec) {
                ActiveSlot& s = *active_[static_cast<size_t>(slot)];
                hf::nemochonk::w115::stamp_decode_start(s.decode_clock_started, s.decode_start_tp, step_wall_tp);
            }
        }

        const int B = static_cast<int>(dec.size());
        const int V = backend_.vocab_size();
        std::vector<int32_t> slot_ids(static_cast<size_t>(B));
        std::vector<int64_t> step_toks(static_cast<size_t>(B));
        std::vector<int32_t> suffix_lens(static_cast<size_t>(B));
        std::vector<int32_t> mtp_suffix_lens(static_cast<size_t>(B));
        std::vector<NemoChonkSampleParams> row_sp(static_cast<size_t>(B));
        std::vector<std::vector<int32_t>> pen_ids(static_cast<size_t>(B));
        std::vector<std::vector<int32_t>> pen_counts(static_cast<size_t>(B));
        std::vector<std::vector<int32_t>> step_bias_ids(static_cast<size_t>(B));
        std::vector<std::vector<float>> step_bias_vals(static_cast<size_t>(B));
        std::vector<int32_t> out_tokens(static_cast<size_t>(B), 0);
        std::array<b4_studio_turbo::B4SlotStepInput, 8> plan_in{};
        bool any_lp = false;
        const bool any_active_lora = backend_lora_guard_needed();
        const int slot_cap = backend_.slot_cap();
        for (int b = 0; b < B; ++b) {
            const int slot = dec[static_cast<size_t>(b)];
            ActiveSlot& s = *active_[static_cast<size_t>(slot)];
            const NemoChonkGenParams& p = s.req.params;
            slot_ids[static_cast<size_t>(b)] = slot;
            step_toks[static_cast<size_t>(b)] = s.pending_input;
            suffix_lens[static_cast<size_t>(b)] = s.suffix_len;
            mtp_suffix_lens[static_cast<size_t>(b)] = s.mtp_suffix_len;
            if (any_active_lora && b == 0) {
                backend_.set_lora_expect_think(s.req.start_in_think);
            }
            const bool has_pen_coeff =
                (std::fabs(p.repetition_penalty - 1.0f) > 1e-5f) ||
                (std::fabs(p.presence_penalty) > 1e-5f) ||
                (std::fabs(p.frequency_penalty) > 1e-5f);
            NemoChonkSampleParams sp{};
            sp.temperature = s.greedy ? 0.0f : p.temperature;
            sp.top_p = s.greedy ? 1.0f : p.top_p;
            sp.min_p = s.greedy ? 0.0f : p.min_p;
            sp.top_k = s.greedy ? 0 : p.top_k;
            sp.repetition_penalty = p.repetition_penalty;
            sp.presence_penalty = p.presence_penalty;
            sp.frequency_penalty = p.frequency_penalty;
            sp.rng_seed = s.greedy ? 0ULL : hetero_splitmix64(s.rng);
            if (!s.pen_counts.empty()) {
                pen_ids[static_cast<size_t>(b)].reserve(s.pen_counts.size());
                pen_counts[static_cast<size_t>(b)].reserve(s.pen_counts.size());
                for (const auto& kv : s.pen_counts) {
                    pen_ids[static_cast<size_t>(b)].push_back(kv.first);
                    pen_counts[static_cast<size_t>(b)].push_back(kv.second);
                }
                sp.penalty_token_ids = pen_ids[static_cast<size_t>(b)].data();
                sp.penalty_token_counts = pen_counts[static_cast<size_t>(b)].data();
                sp.num_penalty_tokens = static_cast<int>(pen_ids[static_cast<size_t>(b)].size());
            }
            const bool nw_now = s.nowait.active_now(s.in_think, s.think_used, s.think_limit);
            // W136-D: soft </think> ramp bias (default OFF, 0 B VRAM).
            const bool w136d_ramp_now = s.conformal_think_stop_enabled && s.in_think &&
                s.conformal_think_close_boost > 0.0 && s.think_close_id >= 0 &&
                s.think_close_id < V && s.think_close_id != s.banned_tok;
            // Temporary biases must not leak into later steps or sibling slots.
            const bool guard_first = s.steps == 0 && s.greedy && !s.req.has_tools &&
                p.stop_sequences.empty() && step0_empty_eos_suppresses_think(s.req.effort_plan.effective_effort);
            const bool guard_close = s.req.has_tools && s.just_closed_think && !s.answer_started;
            const bool guard_eos = opt_.empty_eos_guard && (guard_first || guard_close) &&
                !s.grammar_hooks.active() && s.eos_id >= 0 && s.eos_id < V;
            if (nw_now || guard_eos || w136d_ramp_now) {
                step_bias_ids[static_cast<size_t>(b)] = s.bias_ids;
                step_bias_vals[static_cast<size_t>(b)] = s.bias_vals;
                if (guard_eos) append_step0_empty_eos_biases(
                    s.eos_id, s.req.effort_plan.effective_effort, s.think_open_id, s.think_close_id,
                    V, step_bias_ids[b], step_bias_vals[b]);
                if (nw_now) s.nowait.append_active_biases(
                    s.in_think, s.think_used, s.think_limit, V, s.banned_tok,
                    step_bias_ids[static_cast<size_t>(b)],
                    step_bias_vals[static_cast<size_t>(b)]);
                if (w136d_ramp_now) {
                    step_bias_ids[static_cast<size_t>(b)].push_back(static_cast<int32_t>(s.think_close_id));
                    step_bias_vals[static_cast<size_t>(b)].push_back(
                        static_cast<float>(s.conformal_think_close_boost));
                }
                sp.logit_bias_ids = step_bias_ids[static_cast<size_t>(b)].data();
                sp.logit_bias_vals = step_bias_vals[static_cast<size_t>(b)].data();
                sp.num_logit_bias = static_cast<int>(step_bias_ids[static_cast<size_t>(b)].size());
            } else {
                sp.logit_bias_ids = s.bias_ids.empty() ? nullptr : s.bias_ids.data();
                sp.logit_bias_vals = s.bias_vals.empty() ? nullptr : s.bias_vals.data();
                sp.num_logit_bias = static_cast<int>(s.bias_ids.size());
            }
            row_sp[static_cast<size_t>(b)] = sp;
            const bool need_early_logits =
                s.early_exit.entropy_think_exit > 0.0f &&
                s.early_exit.eligible(s.in_think, s.think_used);
            const bool need_grammar_logits =
                opt_.batch_hugepage_and_unlock && s.grammar_hooks.active() && s.grammar_hooks.should_mask();
            any_lp = any_lp || p.return_logprobs || need_early_logits || need_grammar_logits;
            if (opt_.b4_studio_turbo && b < 8) {
                const auto base_split = b4_studio_turbo::split_hard_bans_and_nowait_bias(
                    s.bias_ids.empty() ? nullptr : s.bias_ids.data(),
                    s.bias_vals.empty() ? nullptr : s.bias_vals.data(),
                    static_cast<int>(s.bias_ids.size()),
                    has_pen_coeff);
                auto& pi = plan_in[static_cast<size_t>(b)];
                pi.slot_id = slot;
                pi.greedy = s.greedy;
                pi.has_penalties = has_pen_coeff;
                // A guarded row needs its own sampler and exactly one verification row.
                pi.has_non_ban_user_bias = guard_eos || !base_split.ok || base_split.num_non_ban > 0;
                pi.nowait_active = nw_now;
                pi.nowait_neg_strength = (nw_now && s.nowait.think_close_ramp <= 0.0f && s.nowait.nowait_bias > 0.0f)
                    ? -std::fabs(s.nowait.nowait_bias)
                    : 0.0f;
                pi.want_logprobs = p.return_logprobs || need_grammar_logits;
                pi.early_exit_eligible = need_early_logits;
                pi.bmtp_live = s.bmtp_live && slot_bmtp_allowed(s);
                pi.has_forced_toks = !s.force_toks.empty();
                pi.has_deferred_out = s.has_deferred || !s.pending_out_q.empty();
                pi.max_new_rem = guard_eos ? 1 : std::max(0, s.max_new - s.emitted);
                pi.suffix_len = s.suffix_len;
                pi.slot_cap = slot_cap;
                pi.think_rem = (s.think_enabled && s.in_think && s.think_limit >= 0)
                    ? std::max(0, s.think_limit - s.think_used)
                    : -1;
                pi.hard_bans[0] = base_split.bans[0];
                pi.hard_bans[1] = base_split.bans[1];
                pi.num_hard_bans = (base_split.bans[0] >= 0 ? 1 : 0) + (base_split.bans[1] >= 0 ? 1 : 0);
                pi.temperature = sp.temperature;
                pi.min_p = sp.min_p;
                pi.rng_seed = sp.rng_seed;
            }
        }

        const int bmtp_k = opt_.b4_studio_turbo ? backend_bmtp_max_k() : 0;
        const b4_studio_turbo::B4BatchStepPlan step_plan = opt_.b4_studio_turbo
            ? b4_studio_turbo::choose_b4_batch_step_mode(plan_in.data(), B, bmtp_k, /*turbo_enabled=*/true)
            : b4_studio_turbo::B4BatchStepPlan{};

        // Wave-86 T3: continuous streaming Batch-MTP round path (strictly per-slot isolated).
        if constexpr (requires(Backend& be,
                               const int32_t* sids,
                               const int64_t* toks,
                               const int32_t* i32p,
                               const int64_t dids[][4],
                               const NemoChonkSampleParams* sp) {
                          be.batch_mtp_max_k();
                          be.draft_mtp_batch(sids, toks, i32p, int{}, int{}, int{}, i32p);
                          be.forward_batch_verify(sids, toks, dids, i32p, i32p, i32p, int{}, int{}, sp, bool{}, int{});
                      }) {
            if (opt_.b4_studio_turbo &&
                step_plan.mode == b4_studio_turbo::B4BatchStepMode::BatchMtpSpeculative) {
                std::vector<int32_t> slot_max_k(static_cast<size_t>(B), 0);
                for (int b = 0; b < B; ++b) slot_max_k[static_cast<size_t>(b)] = step_plan.slot_max_k[b];
                struct ScopedBatchUniformNowait {
                    Backend& be;
                    bool armed = false;
                    ScopedBatchUniformNowait(Backend& b, bool shared_ok, float neg) noexcept : be(b) {
                        if constexpr (requires(Backend& x, float ns) { x.prepare_nowait_batch_uniform(ns); }) {
                            be.prepare_nowait_batch_uniform(shared_ok ? neg : 0.0f);
                            armed = shared_ok && (neg < 0.0f);
                        } else {
                            (void)shared_ok;
                            (void)neg;
                        }
                    }
                    ~ScopedBatchUniformNowait() noexcept {
                        if (armed) {
                            if constexpr (requires(Backend& x, float ns) { x.prepare_nowait_batch_uniform(ns); }) {
                                be.prepare_nowait_batch_uniform(0.0f);
                            }
                        }
                    }
                } nowait_scope(backend_, step_plan.shared_nowait_ok, step_plan.shared_nowait_neg);
                if (!step_plan.all_greedy) {
                    if constexpr (requires(Backend& be, const int32_t* sids, const NemoChonkSampleParams* sp) {
                                      be.prepare_dice_batch_slots(sids, sp, int{}, bool{});
                                  }) {
                        backend_.prepare_dice_batch_slots(slot_ids.data(), row_sp.data(), B, /*allow_dice=*/true);
                    }
                }
                const auto step_t0 = Clock::now();
                NemoChonkEngine::BatchMtpDraftResult draft_res{};
                NemoChonkEngine::BatchMtpVerifyResult v_res{};
                b4_splice::Round splice(b4_splice::Config::from_env());
                w134e::FusionStep fusion; // W134-E (default OFF): Stage-2 SymbolTrie -> FastMTP fusion ledger
                bool w137e_full_cover_skip = false; // Wave-137-E: hoisted so fusion block can skip re-fuse
                bool w136b_full_skip = false;      // Wave-136-B: hoisted for the W144-B hybrid-fill guard
                bool w143a_k0_skip = false;         // Wave-143-A: hoisted so post-verify can attribute it
                // Wave-144-B: hybrid-fill attribution (hoisted for the post-verify EMA accountant).
                bool w144b_hybrid_attr = false;     // this step's slots are attributable to VC or MTP
                bool w144b_vc_filled[NemoChonkEngine::MAX_BATCH_SLOTS] = {};  // slot filled by V-Cache
                bool w137b_trie_armed = false;      // Wave-137-B: hoisted for post-verify zero-sync trie telemetry
                bool w137b_backoff_pending[NemoChonkEngine::MAX_BATCH_SLOTS] = {};
                // WAVE-145-B: hoisted for post-verify attribution of zero-sync host-draft fusions.
                bool w145b_zs_splice8 = false; // backend carries trie_fusion in the 8-arg splice override
                bool w145b_zs_trie = false;    // backend carries trie_fusion in publish_b4_zero_sync_trie_override
                bool w145b_hybrid_on = false;  // W144-B hybrid drafter active for this batch
                bool w145b_rcu_on = false;     // W144-E RCU repo-trie bridge active for this batch
                bool w145b_row_host[NemoChonkEngine::MAX_BATCH_SLOTS] = {};   // row carries a V-Cache/RCU candidate
                int  w145b_row_base_k[NemoChonkEngine::MAX_BATCH_SLOTS] = {};  // drafter tokens (front) in the candidate
                int  w145b_row_rcu_k[NemoChonkEngine::MAX_BATCH_SLOTS] = {};   // RCU-contributed tokens (tail) in the candidate
                try {
                    auto guard_close = [&](const ActiveSlot& s) {
                        const bool persistent = s.persistent_enabled && s.bmtp_live && slot_bmtp_allowed(s) &&
                            !s.persistent_ctrl.disabled_for_turn &&
                            s.persistent_ctrl.active() && s.think_close_id >= 0;
                        return persistent || (opt_.empty_eos_guard && s.req.has_tools &&
                            s.in_think && !s.answer_started && !s.grammar_hooks.active());
                    };
                    auto mtp = [&] {
                        return backend_.draft_mtp_batch(
                            slot_ids.data(), step_toks.data(), mtp_suffix_lens.data(),
                            /*shared_prefix_len=*/0, B, bmtp_k, slot_max_k.data());
                    };
                    bool specdepth_keep = false;
                    // W137-B (NEFON_B4_ZERO_SYNC_TRIE_FUSION): pre-draft host SymbolTrie candidates
                    // for zero-sync 3-way fusion (uses ONLY already-committed tokens, before mtp()).
                    int32_t w137b_trie_k_arr[NemoChonkEngine::MAX_BATCH_SLOTS] = {};
                    int32_t w137b_trie_ids_arr[NemoChonkEngine::MAX_BATCH_SLOTS][4] = {};
                    const float w137b_mtp_prob_max = static_cast<float>(w134e::threeway_mtp_prob_max());
                    const bool w137b_trie_flag = w134e::threeway_fusion_enabled() &&
                        w134e::parse_bool_env(std::getenv("NEFON_B4_ZERO_SYNC_TRIE_FUSION")) && B <= 4;
                    auto w137b_compute_trie = [&]() {
                        if (!w137b_trie_flag) return;
                        const int w135d_min_depth = w134e::threeway_min_depth();
                        const int32_t w135d_min_count = w134e::threeway_min_count();
                        const double w135d_min_conf = w134e::threeway_min_conf();
                        w137b_trie_armed = true;
                        for (int b = 0; b < B; ++b) {
                            ActiveSlot& s = *active_[dec[b]];
                            if (splice.suffix.draft_k[b] != 0) continue; // SpecSplice raw candidate exists
                            if (!s.symbol_trie || !s.force_toks.empty()) continue;
                            if (s.w135d_trie_backoff_remaining > 0) {
                                // Defer decrement to post-verify: only decrement on zero-sync steps
                                // (legacy non-zero-sync path handles its own decrement).
                                w137b_backoff_pending[b] = true;
                                continue;
                            }
                            const int limit = std::clamp(slot_max_k[b], 0, 4);
                            if (limit < 1) continue;
                            int32_t raw[w134e::kTrieMaxDraft] = {};
                            const int k_raw = s.symbol_trie->draft_continuation_raw(
                                raw, limit, w135d_min_conf, w135d_min_depth, w135d_min_count);
                            const int k_ok = apply_speculative_phase_barrier(
                                raw, k_raw, s.think_open_id, s.think_close_id, s.eos_id,
                                [&](int64_t t) { return t < 0 || t >= V || backend_.is_stop_token(t); });
                            for (int j = 0; j < k_ok; ++j) w137b_trie_ids_arr[b][j] = raw[j];
                            w137b_trie_k_arr[b] = static_cast<int32_t>(k_ok);
                        }
                    };

                    // WAVE-145-B: hoist the W144-B hybrid-fill + W144-E RCU repo-trie candidates into the
                    // pre-MTP W137-B zero-sync override channel. The engine merges them on device with the
                    // SAME decide_trie_fusion cascade (SpecSplice > trie front [mtp_prob_max gate] >
                    // FastMTP), so both fire on 100% of Zero-Sync steps with 0 engine changes and
                    // 0 extra HIP graph keys. Published ONLY when the engine is guaranteed to honor a
                    // trie_fusion override (live phase on AND (SpecSplice K4 on OR trie-fusion flag on));
                    // otherwise nothing is published and the legacy host path below is the only consumer.
                    if constexpr (requires { backend_.splice_engine().w135c_b4_zero_sync_live_phase_telemetry(); }) {
                        const auto w145c_t = backend_.splice_engine().w135c_b4_zero_sync_live_phase_telemetry();
                        if constexpr (requires(Backend& be, const int32_t* s, int n, float p, const int32_t* k,
                                               const int32_t (*ids)[4]) {
                                              be.splice_engine().publish_b4_zero_sync_trie_override(s, n, p, k, ids);
                                          }) {
                            w145b_zs_trie = w145c_t.enabled && w145c_t.dv_trie_fusion_enabled;
                        }
                        if constexpr (requires(Backend& be, const int32_t* s, int n, int bud, bool keep,
                                               NemoChonkEngine::BatchMtpDraftResult sf, bool tf, float p,
                                               const int32_t* k, const int32_t (*ids)[4]) {
                                              be.splice_engine().publish_b4_zero_sync_splice_override(
                                                  s, n, bud, keep, sf, tf, p, k, ids);
                                          }) {
                            w145b_zs_splice8 = w145c_t.enabled && b4_splice::enabled();
                        }
                    }
                    w145b_hybrid_on = vcache_drafter_ && vcache_drafter_->hybrid_enabled() && B <= w143a::kSlots;
                    w145b_rcu_on = (rcu_repo_trie_ != nullptr) && B <= w143a::kSlots;
                    auto w145b_inject_host_drafts = [&](bool allowed) {
                        if (!allowed) return;
                        zs_steps_eligible_.fetch_add(1u, std::memory_order_relaxed);
                        const bool w154b_zs_follow_on = parse_b4_mtp_copy_follow_env();
                        if (!(w145b_hybrid_on || w145b_rcu_on || w154b_zs_follow_on)) return;
                        w143a::VCacheGrammarDrafter::HybridPlan w145b_plan{};
                        w143a::DraftDomain w145b_dom[w143a::kSlots] = {};
                        if (w145b_hybrid_on) {
                            for (int b = 0; b < B; ++b) {
                                const ActiveSlot& s = *active_[dec[b]];
                                w145b_dom[b] = w144b::derive_domain(
                                    s.lora_adapter, s.grammar_hooks.active() || s.req.has_tools);
                            }
                            // The MTP shape is unknown before draft_mtp_batch: the per-slot want_k ceiling is
                            // the shape proxy; the device fusion then takes min(trie_k, k_mtp) tokens, so
                            // draft_k (and the graph key) never change.
                            w145b_plan = vcache_drafter_->evaluate_hybrid_fill(B, slot_max_k.data(), dec.data(), w145b_dom);
                        }
                        int armed_rows = 0, hybrid_rows = 0, rcu_rows = 0;
                        int zs_follow_used_m = B;
                        for (int b0 = 0; b0 < B; ++b0) {
                            if (splice.suffix.draft_k[b0] > 0) zs_follow_used_m += splice.suffix.draft_k[b0];
                        }
                        int zs_follow_rem_m = std::max(0, 12 - zs_follow_used_m);
                        for (int b = 0; b < B; ++b) {
                            if (splice.suffix.draft_k[b] != 0) continue; // SpecSplice owns the row
                            ActiveSlot& s = *active_[dec[b]];
                            if (!s.force_toks.empty()) continue;
                            const int limit = std::clamp(slot_max_k[b], 0, w143a::kMaxDraft);
                            if (limit < 1) continue;
                            int32_t ids[w143a::kMaxDraft] = {};
                            int k = 0;
                            if (vcache_drafter_) {
                                const w143a::Draft d = vcache_drafter_->read_draft(dec[b]);
                                k = d.ready ? std::min(d.k, limit) : 0;
                                for (int j = 0; j < k; ++j) ids[j] = d.ids[j];
                            }
                            const int base_k = k;
                            int rcu_k = 0;
                            if (rcu_repo_trie_) {
                                const int k2 = rcu_repo_trie_->propose(dec[b], ids, k, limit);
                                rcu_k = std::max(0, k2 - k);
                                k = k2;
                            }
                            // Wave-153-E + Wave-154-B (default OFF): MtpCopyFollowChainer follow() extension
                            // over s.splice AND normalized tool-text tail cache within exact limit and M <= 12.
                            const bool has_splice_ids = s.splice && !s.splice->ids.empty();
                            const bool has_norm_tail = s.tool_follow_cache && s.tool_follow_cache->has_normalized();
                            const int follow_limit = std::min({limit, 4, k + zs_follow_rem_m});
                            if (w154b_zs_follow_on && k < follow_limit &&
                                (has_splice_ids || has_norm_tail)) {
                                auto is_bar = [&](int64_t t) {
                                    return (s.think_open_id >= 0 && t == s.think_open_id) ||
                                           (s.think_close_id >= 0 && t == s.think_close_id) ||
                                           (s.eos_id >= 0 && t == s.eos_id) ||
                                           t < 0 || t >= V || backend_.is_stop_token(t);
                                };
                                int follow_added = 0;
                                if (has_splice_ids) {
                                    const auto fres = w153e::MtpCopyFollowChainer::chain_follow(
                                        s.splice->ids.data(), s.splice->ids.size(), ids, k, follow_limit,
                                        is_bar, ids);
                                    if (fres.follow_k > 0) {
                                        follow_added += fres.follow_k;
                                        k = fres.total_k;
                                    }
                                }
                                if (k < follow_limit && has_norm_tail) {
                                    std::array<int64_t, w154b::kRecentTailCap> qbuf{};
                                    const int64_t* qptr = nullptr;
                                    size_t qlen = 0u;
                                    if (s.tool_follow_cache && !s.tool_follow_cache->recent_tail.empty()) {
                                        qlen = s.tool_follow_cache->recent_tail.linearize(qbuf.data(), qbuf.size());
                                        qptr = qbuf.data();
                                    } else if (has_splice_ids) {
                                        qptr = s.splice->ids.data();
                                        qlen = s.splice->ids.size();
                                    }
                                    const auto nres = w154b::chain_follow_cross_corpus(
                                        s.tool_follow_cache->norm_tokens.data(),
                                        s.tool_follow_cache->norm_tokens.size(),
                                        qptr, qlen, ids, k, follow_limit, is_bar, ids);
                                    if (nres.follow_k > 0) {
                                        follow_added += nres.follow_k;
                                        k = nres.total_k;
                                    }
                                }
                                if (follow_added > 0) {
                                    zs_follow_rem_m = std::max(0, zs_follow_rem_m - follow_added);
                                    w153e_follow_calls_.fetch_add(1u, std::memory_order_relaxed);
                                    w153e_follow_tokens_added_.fetch_add(static_cast<uint64_t>(follow_added), std::memory_order_relaxed);
                                    w153e::telemetry().mtp_copy_follow_calls.fetch_add(1u, std::memory_order_relaxed);
                                    w153e::telemetry().mtp_copy_follow_tokens_added.fetch_add(static_cast<uint64_t>(follow_added), std::memory_order_relaxed);
                                }
                            }
                            if (k < 1) continue;
                            if (w154b_zs_follow_on && k > 0) {
                                zs_follow_rem_m = std::max(0, zs_follow_rem_m - std::min(k, zs_follow_rem_m));
                            }
                            if (w145b_hybrid_on && !w145b_plan.use_vc[b]) {
                                // Respect the hybrid verdict on a pure-drafter draft. When only the RCU trie
                                // supplies the host draft (drafter empty -> plan reason "coverage"), re-run the
                                // SAME pure policy on the augmented candidate (kmax_ok latch approximated
                                // conservatively) so the V-Cache acceptance EMAs still arbitrate.
                                if (!(rcu_k > 0 && base_k == 0)) continue;
                                const w143a::VCacheGrammarDrafter::HybridSlotState st = vcache_drafter_->hybrid_state(dec[b]);
                                w144b::HybridConfig hc = vcache_drafter_->hybrid_config();
                                hc.enabled = true;
                                w144b::HybridSlotInput in{};
                                in.p_vc = st.p_vc;
                                in.p_mtp = st.p_mtp;
                                in.n_vc = st.n_vc;
                                in.n_mtp = st.n_mtp;
                                in.vc_k = k;
                                in.mtp_k = limit;
                                in.consec_vc = st.consec_vc;
                                in.since_vc = st.since_vc;
                                in.kmax_ok = st.p_vc >= w144b::kStkcaEnter;
                                const w144b::HybridDecision hd = w144b::decide_hybrid_fill(hc, in, w145b_dom[b]);
                                if (!hd.use_vc) {
                                    if (std::strcmp(hd.reason, "mtp_wins") == 0) {
                                        w143a::telemetry().hybrid_mtp_wins.fetch_add(1, std::memory_order_relaxed);
                                    }
                                    continue;
                                }
                                if (std::strcmp(hd.reason, "vc_probe") == 0) {
                                    w143a::telemetry().hybrid_probes.fetch_add(1, std::memory_order_relaxed);
                                } else {
                                    w143a::telemetry().hybrid_vc_wins.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            const int k_ok = apply_speculative_phase_barrier(
                                ids, k, s.think_open_id, s.think_close_id, s.eos_id,
                                [&](int64_t t) { return t < 0 || t >= V || backend_.is_stop_token(t); });
                            if (k_ok < 1) continue;
                            for (int j = 0; j < k_ok; ++j) w137b_trie_ids_arr[b][j] = ids[j];
                            w137b_trie_k_arr[b] = static_cast<int32_t>(k_ok);
                            w145b_row_host[b] = true;
                            w145b_row_base_k[b] = std::min(base_k, k_ok);
                            w145b_row_rcu_k[b] = std::max(0, std::min(rcu_k, k_ok - base_k));
                            w137b_trie_armed = true;
                            ++armed_rows;
                            if (w145b_hybrid_on) ++hybrid_rows;
                            if (w145b_row_rcu_k[b] > 0) ++rcu_rows;
                        }
                        if (armed_rows > 0) {
                            zs_steps_injected_.fetch_add(1u, std::memory_order_relaxed);
                            zs_hybrid_armed_rows_.fetch_add(static_cast<uint64_t>(hybrid_rows), std::memory_order_relaxed);
                            if (rcu_repo_trie_) rcu_repo_trie_->note_zs_armed(rcu_rows);
                        }
                    };
                    if constexpr (requires { backend_.splice_engine(); }) {
                        if (b4_splice::enabled()) {
                            auto& eng = backend_.splice_engine();
                            // SpecDepth consumes MTP confidence to select the target. Preserve its inputs.
                            specdepth_keep = eng.b4_specdepth_enabled();
                            const int budget = eng.b4_splice_budget(B);
                            if (B <= 4) {
                                for (int b = 0; b < B; ++b) {
                                    const auto& s = *active_[dec[b]];
                                    if (!s.splice || !s.force_toks.empty() || slot_max_k[b] < 1) continue;
                                    const int limit = std::min(slot_max_k[b],
                                        eng.b4_splice_limit(dec[b], mtp_suffix_lens[b], guard_close(s)));
                                    splice.suffix.draft_k[b] = s.splice->lookup(
                                        limit, s.think_open_id, s.think_close_id, s.eos_id,
                                        [&](int64_t t) { return t < 0 || t >= V || backend_.is_stop_token(t); },
                                        splice.suffix.draft_ids[b]);
                                }
                                // W137-B: pre-draft SymbolTrie lookup (right next to splice lookup, before mtp()).
                                w137b_compute_trie();
                                // WAVE-145-B: V-Cache (W144-B) + RCU repo-trie (W144-E) candidates ride the
                                // same published override (priority over the SymbolTrie candidate per row).
                                w145b_inject_host_drafts(w145b_zs_splice8);
                            }
                            // Wave-136-B Lever 1 (default OFF): skip MTP entirely when all drafting slots
                            // have SpecSplice hits (>=2, matching select() skip threshold) and SpecDepth
                            // can use NoDraft EMA (or is off). 100% TVD=0: draft source changes only.
                            bool w136b_ema_on = false;
                            if constexpr (requires { eng.b4_specdepth_nodraft_ema_enabled(); }) {
                                w136b_ema_on = eng.b4_specdepth_nodraft_ema_enabled();
                            }
                            const bool w136b_lever1 = (B <= 4) && b4_splice::skip_mtp_with_ema_enabled() &&
                                specdepth_keep && w136b_ema_on;
                            w136b_full_skip = false;
                            if (w136b_lever1 && budget >= 2 * B) {
                                w136b_full_skip = true;
                                for (int b = 0; b < B; ++b) {
                                    if (slot_max_k[static_cast<size_t>(b)] < 1 || splice.suffix.draft_k[b] < 2) {
                                        w136b_full_skip = false;
                                        break;
                                    }
                                }
                            }
                            // Wave-137-E (default OFF): skip MTP when ALL active slots are already fully covered
                            // by SpecSplice OR a high-confidence W135-D SymbolTrie candidate (TVD=0: exact verify).
                            w137e_full_cover_skip = false;
                            NemoChonkEngine::BatchMtpDraftResult w137e_prefill_res{};
                            if (!w136b_full_skip &&
                                w134e::threeway_full_cover_skip_mtp_enabled() &&
                                w134e::threeway_fusion_enabled() &&
                                b4_splice::skip_mtp_with_ema_enabled() &&
                                B <= 4 && specdepth_keep && w136b_ema_on && budget >= 2 * B) {
                                w137e_full_cover_skip = true;
                                const int w135d_min_depth = w134e::threeway_min_depth();
                                const int32_t w135d_min_count = w134e::threeway_min_count();
                                const double w135d_min_conf = w134e::threeway_min_conf();
                                const double w135d_mtp_prob_max = w134e::threeway_mtp_prob_max();
                                const double w135d_ema_floor = w134e::threeway_ema_floor();
                                int budget_left = budget;
                                for (int b = 0; b < B; ++b) budget_left -= 2; // reserve fallback slots like select(skip=true)
                                for (int b = 0; b < B && w137e_full_cover_skip; ++b) {
                                    const int want_k = slot_max_k[static_cast<size_t>(b)];
                                    if (want_k < 1) { w137e_full_cover_skip = false; break; }
                                    const int splice_k = splice.suffix.draft_k[b];
                                    if (splice_k >= 2 && splice_k >= want_k) {
                                        // SpecSplice already fully covers this slot.
                                        const int old = 2;
                                        int k = std::min(splice_k, old + std::max(0, budget_left));
                                        if (k < 2 || budget_left < 0) { w137e_full_cover_skip = false; break; }
                                        budget_left += old - k;
                                        w137e_prefill_res.draft_k[b] = k;
                                        std::copy_n(splice.suffix.draft_ids[b], k, w137e_prefill_res.draft_ids[b]);
                                        continue;
                                    }
                                    // Try SymbolTrie full-cover candidate (W135-D gates).
                                    ActiveSlot& ss = *active_[dec[b]];
                                    if (!ss.symbol_trie || !ss.force_toks.empty()) { w137e_full_cover_skip = false; break; }
                                    if (ss.w135d_trie_backoff_remaining > 0) { w137e_full_cover_skip = false; break; }
                                    if (ss.w135d_trie_drafted_tokens >= 12 && ss.w135d_trie_acc_ema < w135d_ema_floor) {
                                        w137e_full_cover_skip = false; break;
                                    }
                                    bool mtp_highconf = false;
                                    if constexpr (requires(Backend& x) {
                                                      x.splice_engine().last_batch_draft_prob_valid(int{});
                                                      x.splice_engine().last_batch_draft_prob(int{});
                                                  }) {
                                        const int slot_id = dec[b];
                                        auto& eng2 = backend_.splice_engine();
                                        if (eng2.last_batch_draft_prob_valid(slot_id)) {
                                            const double mtp_p = static_cast<double>(eng2.last_batch_draft_prob(slot_id));
                                            if (std::isfinite(mtp_p) && mtp_p >= w135d_mtp_prob_max) mtp_highconf = true;
                                        }
                                    }
                                    if (mtp_highconf) { w137e_full_cover_skip = false; break; }
                                    int32_t raw[w134e::kTrieMaxDraft] = {};
                                    const int k_raw = ss.symbol_trie->draft_continuation_raw(
                                        raw, want_k, w135d_min_conf, w135d_min_depth, w135d_min_count);
                                    const int k_ok = apply_speculative_phase_barrier(raw, k_raw, ss.think_open_id, ss.think_close_id,
                                        ss.eos_id, [&](int64_t t) { return t < 0 || t >= V || backend_.is_stop_token(t); });
                                    if (k_ok < 2 || k_ok < want_k) { w137e_full_cover_skip = false; break; }
                                    const int old = 2;
                                    int k = std::min(k_ok, old + std::max(0, budget_left));
                                    if (k < 2 || k < want_k || budget_left < 0) { w137e_full_cover_skip = false; break; }
                                    budget_left += old - k;
                                    w137e_prefill_res.draft_k[b] = k;
                                    for (int j = 0; j < k; ++j) w137e_prefill_res.draft_ids[b][j] = raw[j];
                                }
                            }
                            // Wave-143-A (default OFF): read the CCD0 worker's precomputed drafts
                            // BEFORE launching MTP. When every active slot is fully covered and
                            // certified, the whole GPU MTP pass is skipped and the exact host
                            // drafts go straight into the unchanged verify (TVD=0). Adds no GPU
                            // sync and no graph key, so W137-D Zero-Sync is unaffected.
                            NemoChonkEngine::BatchMtpDraftResult w143a_prefill{};
                            if (!w136b_full_skip && !w137e_full_cover_skip && vcache_drafter_ &&
                                vcache_drafter_->k0_enabled() && B <= w143a::kSlots) {
                                // Wave-144-B (N91-Inv30B): the K=0 gate is now strict. Row b is
                                // the ACTIVE slot dec[b] (tokens are published to dec[b]; the
                                // previous read_draft(b) diverged whenever dec[b] != b), and the
                                // domain is derived from request METADATA only: the effective LoRA
                                // cassette (slot3a -> Coding, slot3b -> Lean), an active grammar
                                // schema (grammar_hooks) or a bound tool schema (has_tools) (-> Json),
                                // otherwise Prose, which never certifies K=0.
                                int w143a_slot[w143a::kSlots] = {};
                                w143a::DraftDomain w144b_domain[w143a::kSlots] = {};
                                int w143a_want[w143a::kSlots] = {};
                                w143a::Draft w143a_drafts[w143a::kSlots];
                                for (int b = 0; b < B; ++b) {
                                    const int slot = dec[b];
                                    const ActiveSlot& s = *active_[slot];
                                    const bool w144b_json = s.grammar_hooks.active() || s.req.has_tools;
                                    w143a_slot[b] = slot;
                                    w144b_domain[b] = w144b::derive_domain(s.lora_adapter, w144b_json);
                                    w143a_want[b] = slot_max_k[static_cast<size_t>(b)];
                                    w143a_drafts[b] = vcache_drafter_->read_draft(slot);
                                    // WAVE-145-B (default OFF): cross-agent repo fallback / augmentation from the
                                    // CCD0 RCU suffix-trie; only extends a SHORT draft, exact GPU-verified (TVD=0).
                                    if (rcu_repo_trie_) rcu_augment_draft(slot, w143a_drafts[b], w143a_want[b]);
                                }
                                const auto w143a_k0 = vcache_drafter_->evaluate_k0(
                                    B, w143a_want, w143a_drafts, budget, w143a_slot, w144b_domain);
                                if (w143a_k0.skip) {
                                    w143a_k0_skip = true;
                                    for (int b = 0; b < B; ++b) {
                                        w143a_prefill.draft_k[b] = w143a_k0.k[b];
                                        for (int j = 0; j < w143a_k0.k[b] && j < 4; ++j) {
                                            w143a_prefill.draft_ids[b][j] = w143a_drafts[b].ids[j];
                                        }
                                    }
                                }
                            }
                            if (w136b_full_skip) {
                                // No MTP run: clear draft prob so W134-D NoDraft EMA rescue engages.
                                for (int b = 0; b < B; ++b) eng.clear_spliced_draft_prob(dec[b]);
                                draft_res = splice.select(B, budget, /*keep_shape=*/false,
                                    []() { return NemoChonkEngine::BatchMtpDraftResult{}; });
                            } else if (w143a_k0_skip) {
                                // Wave-143-A: certified K=0. No MTP pass runs at all (-3.5 ms/step
                                // of GPU draft time); the exact host drafts feed the unchanged
                                // verify, so the sampled distribution is bit-identical (TVD=0).
                                // Clear draft prob so W134-D NoDraft EMA rescue engages, exactly
                                // like the W136-B Lever-1 and W137-E skips do.
                                for (int b = 0; b < B; ++b) eng.clear_spliced_draft_prob(dec[b]);
                                draft_res = w143a_prefill;
                                splice.skip = false; // W143-A has its own b4_vcache_drafter_k0_skips
                            } else if (w137e_full_cover_skip) {
                                // W137-E: full-cover skip (SpecSplice or SymbolTrie). No MTP run.
                                // Clear draft prob so W134-D NoDraft EMA rescue engages (same as W136-B Lever 1).
                                for (int b = 0; b < B; ++b) eng.clear_spliced_draft_prob(dec[b]);
                                draft_res = w137e_prefill_res;
                                splice.skip = false; // keep b4_specsplice_mtp_skipped_steps unchanged (W137-E has its own counter)
                                w134e::threeway_telemetry().full_cover_mtp_skipped_steps.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                // Wave-135-C + Wave-137-B: hand THIS step's raw suffix + pre-draft SymbolTrie
                                // candidates to the engine BEFORE draft_mtp_batch so zero-sync merges both on device.
                                if constexpr (requires {
                                                  eng.publish_b4_zero_sync_splice_override(
                                                      slot_ids.data(), B, budget, specdepth_keep, splice.suffix,
                                                      w137b_trie_armed, w137b_mtp_prob_max,
                                                      w137b_trie_k_arr, w137b_trie_ids_arr);
                                              }) {
                                    eng.publish_b4_zero_sync_splice_override(
                                        slot_ids.data(), B, budget, specdepth_keep, splice.suffix,
                                        w137b_trie_armed, w137b_mtp_prob_max,
                                        w137b_trie_k_arr, w137b_trie_ids_arr);
                                } else if constexpr (requires {
                                                  eng.publish_b4_zero_sync_splice_override(
                                                      slot_ids.data(), B, budget, specdepth_keep, splice.suffix);
                                              }) {
                                    eng.publish_b4_zero_sync_splice_override(
                                        slot_ids.data(), B, budget, specdepth_keep, splice.suffix);
                                }
                                draft_res = (B <= 4) ? splice.select(B, budget, specdepth_keep, mtp) : mtp();
                                // Legacy clear runs on the POST-select (merged) count. A zero-sync step defers it to
                                // the engine (same merged count after the Verify sync).
                                for (int b = 0; !specdepth_keep && b < B && !draft_res.zero_sync; ++b)
                                    if (splice.suffix.draft_k[b]) eng.clear_spliced_draft_prob(dec[b]);
                            }
                        } else {
                            // W137-B: no SpecSplice path, but zero-sync trie fusion may still be armed.
                            w137b_compute_trie();
                            // WAVE-145-B: certified K=0 host path (W143-A + RCU augmentation) also runs when
                            // SpecSplice K4 is off (same fail-closed gate, TVD=0 exact verify).
                            NemoChonkEngine::BatchMtpDraftResult w143a_prefill{};
                            if (vcache_drafter_ && vcache_drafter_->k0_enabled() && B <= w143a::kSlots) {
                                int w143a_slot[w143a::kSlots] = {};
                                w143a::DraftDomain w144b_domain[w143a::kSlots] = {};
                                int w143a_want[w143a::kSlots] = {};
                                w143a::Draft w143a_drafts[w143a::kSlots];
                                int w143a_budget = 0;
                                // Clamp per-slot K=0 target to the Elastic-12 ceiling (B + sum(k) <= 12) so
                                // B=3 (k<=3) and B=4 (k<=2) can certify instead of tripping elastic12_ceiling.
                                const int w143a_cap_k = std::min(w143a::kMaxDraft, std::max(0, (w143a::kSpecMCeiling - B) / B));
                                for (int b = 0; b < B; ++b) {
                                    const int slot = dec[b];
                                    const ActiveSlot& s = *active_[slot];
                                    const bool w144b_json = s.grammar_hooks.active() || s.req.has_tools;
                                    w143a_slot[b] = slot;
                                    w144b_domain[b] = w144b::derive_domain(s.lora_adapter, w144b_json);
                                    w143a_want[b] = std::min(static_cast<int>(slot_max_k[static_cast<size_t>(b)]), w143a_cap_k);
                                    w143a_budget += w143a_want[b];
                                    w143a_drafts[b] = vcache_drafter_->read_draft(slot);
                                    if (rcu_repo_trie_) rcu_augment_draft(slot, w143a_drafts[b], w143a_want[b]);
                                }
                                const auto w143a_k0 = vcache_drafter_->evaluate_k0(
                                    B, w143a_want, w143a_drafts, w143a_budget, w143a_slot, w144b_domain);
                                if (w143a_k0.skip) {
                                    w143a_k0_skip = true;
                                    for (int b = 0; b < B; ++b) {
                                        w143a_prefill.draft_k[b] = w143a_k0.k[b];
                                        for (int j = 0; j < w143a_k0.k[b] && j < 4; ++j) {
                                            w143a_prefill.draft_ids[b][j] = w143a_drafts[b].ids[j];
                                        }
                                    }
                                }
                            }
                            if (w143a_k0_skip) {
                                auto& eng = backend_.splice_engine();
                                if constexpr (requires(decltype(eng)& e, int sl) { e.clear_spliced_draft_prob(sl); }) {
                                    for (int b = 0; b < B; ++b) eng.clear_spliced_draft_prob(dec[b]);
                                }
                                draft_res = w143a_prefill;
                            } else {
                                // WAVE-145-B: V-Cache (W144-B) + RCU repo-trie (W144-E) candidates ride the
                                // same published trie override (priority over the SymbolTrie candidate per row).
                                w145b_inject_host_drafts(w145b_zs_trie);
                                if (w137b_trie_armed) {
                                    auto& eng = backend_.splice_engine();
                                    if constexpr (requires {
                                                      eng.publish_b4_zero_sync_trie_override(
                                                          slot_ids.data(), B, w137b_mtp_prob_max,
                                                          w137b_trie_k_arr, w137b_trie_ids_arr);
                                                  }) {
                                        eng.publish_b4_zero_sync_trie_override(
                                            slot_ids.data(), B, w137b_mtp_prob_max,
                                            w137b_trie_k_arr, w137b_trie_ids_arr);
                                    }
                                }
                                draft_res = mtp();
                            }
                        }
                    } else {
                        // No splice_engine backend; zero-sync trie fusion unavailable.
                        w137b_compute_trie();
                        draft_res = mtp();
                    }
                    // Wave-153-E + Wave-154-B (default OFF): MTP+Copy follow() chaining on non-zero-sync drafts.
                    // Fires over s.splice, normalized tool-text tail cache, and/or RCU repo-trie.
                    // Strictly respects per-slot slot_max_k[b], BatchMtpDraftResult cap (4), and M <= 12.
                    if (parse_b4_mtp_copy_follow_env() && B <= 4 && !draft_res.zero_sync &&
                        !w136b_full_skip && !w137e_full_cover_skip && !w143a_k0_skip) {
                        int used_m = B;
                        for (int b = 0; b < B; ++b) used_m += std::max(0, draft_res.draft_k[b]);
                        int rem_m = std::max(0, 12 - used_m);
                        for (int b = 0; b < B && rem_m > 0; ++b) {
                            ActiveSlot& s = *active_[dec[b]];
                            if (!s.force_toks.empty()) continue;
                            const bool has_splice_ids = s.splice && !s.splice->ids.empty();
                            const bool has_norm_tail = s.tool_follow_cache && s.tool_follow_cache->has_normalized();
                            const bool has_rcu = rcu_repo_trie_ && dec[b] < w144e::kRcuBridgeSlots;
                            if (!has_splice_ids && !has_norm_tail && !has_rcu) continue;
                            const int k0 = std::clamp(draft_res.draft_k[b], 0, 4);
                            const int k_cap = std::min({static_cast<int>(slot_max_k[static_cast<size_t>(b)]), 4, k0 + rem_m});
                            if (k0 >= k_cap) continue;
                            int32_t fbuf[4] = {};
                            for (int j = 0; j < k0; ++j) fbuf[j] = static_cast<int32_t>(draft_res.draft_ids[b][j]);
                            int cur_k = k0;
                            int total_added = 0;
                            bool used_rcu = false;
                            auto is_bar = [&](int64_t t) {
                                return (s.think_open_id >= 0 && t == s.think_open_id) ||
                                       (s.think_close_id >= 0 && t == s.think_close_id) ||
                                       (s.eos_id >= 0 && t == s.eos_id) ||
                                       t < 0 || t >= V || backend_.is_stop_token(t);
                            };
                            std::function<int(int32_t*, int, int)> rcu_cb;
                            if (has_rcu) {
                                const int sl = dec[b];
                                rcu_cb = [this, sl](int32_t* buf, int kc, int km) -> int {
                                    return rcu_repo_trie_->propose(sl, buf, kc, km);
                                };
                            }
                            if (has_splice_ids) {
                                const auto fres = w153e::MtpCopyFollowChainer::chain_follow(
                                    s.splice->ids.data(), s.splice->ids.size(), fbuf, cur_k, k_cap,
                                    is_bar, fbuf, (!has_norm_tail ? rcu_cb : std::function<int(int32_t*, int, int)>{}));
                                if (fres.follow_k > 0) {
                                    total_added += fres.follow_k;
                                    cur_k = fres.total_k;
                                    if (fres.used_rcu) used_rcu = true;
                                }
                            }
                            if (cur_k < k_cap && has_norm_tail) {
                                std::array<int64_t, w154b::kRecentTailCap> qbuf{};
                                const int64_t* qptr = nullptr;
                                size_t qlen = 0u;
                                if (s.tool_follow_cache && !s.tool_follow_cache->recent_tail.empty()) {
                                    qlen = s.tool_follow_cache->recent_tail.linearize(qbuf.data(), qbuf.size());
                                    qptr = qbuf.data();
                                } else if (has_splice_ids) {
                                    qptr = s.splice->ids.data();
                                    qlen = s.splice->ids.size();
                                }
                                const auto nres = w154b::chain_follow_cross_corpus(
                                    s.tool_follow_cache->norm_tokens.data(),
                                    s.tool_follow_cache->norm_tokens.size(),
                                    qptr, qlen, fbuf, cur_k, k_cap, is_bar, fbuf, rcu_cb);
                                if (nres.follow_k > 0) {
                                    total_added += nres.follow_k;
                                    cur_k = nres.total_k;
                                    if (nres.used_rcu) used_rcu = true;
                                }
                            } else if (total_added == 0 && !has_splice_ids && !has_norm_tail && has_rcu) {
                                const auto rres = w154b::chain_follow_cross_corpus(
                                    nullptr, 0u, nullptr, 0u, fbuf, cur_k, k_cap, is_bar, fbuf, rcu_cb);
                                if (rres.follow_k > 0) {
                                    total_added += rres.follow_k;
                                    cur_k = rres.total_k;
                                    if (rres.used_rcu) used_rcu = true;
                                }
                            }
                            if (total_added > 0) {
                                for (int j = k0; j < cur_k && j < 4; ++j) {
                                    draft_res.draft_ids[b][j] = fbuf[j];
                                }
                                draft_res.draft_k[b] = cur_k;
                                rem_m -= total_added;
                                w153e_follow_calls_.fetch_add(1u, std::memory_order_relaxed);
                                w153e_follow_tokens_added_.fetch_add(static_cast<uint64_t>(total_added), std::memory_order_relaxed);
                                w153e::telemetry().mtp_copy_follow_calls.fetch_add(1u, std::memory_order_relaxed);
                                w153e::telemetry().mtp_copy_follow_tokens_added.fetch_add(static_cast<uint64_t>(total_added), std::memory_order_relaxed);
                                if (used_rcu) {
                                    w153e_follow_rcu_used_.fetch_add(1u, std::memory_order_relaxed);
                                    w153e::telemetry().mtp_copy_follow_rcu_used.fetch_add(1u, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                    // W134-E (default OFF): Stage-2 CPU SymbolTrie -> FastMTP fusion on the slots where
                    // SpecSplice did NOT fire. The trie only fills the EXACT FastMTP shape (draft_k is never
                    // changed: M <= 12 hard cliff, 0 extra HIP graph keys, b4_specdepth/W133-E compatible),
                    // every trie token passes apply_speculative_phase_barrier and is exact-verified below.
                    // W135-D: precision gates (min_depth/min_count/min_conf), MTP-high-conf skip, and
                    // per-slot EMA backoff self-protection (all default to strict live-safe values).
                    if (w134e::threeway_fusion_enabled() && B <= 4 && !draft_res.zero_sync && !w137e_full_cover_skip) {
                        const int w135d_min_depth = w134e::threeway_min_depth();
                        const int32_t w135d_min_count = w134e::threeway_min_count();
                        const double w135d_min_conf = w134e::threeway_min_conf();
                        const double w135d_mtp_prob_max = w134e::threeway_mtp_prob_max();
                        fusion = w134e::fuse_step(draft_res, B, splice.suffix.draft_k,
                            [&](int b, int old_k, int32_t* out) {
                                ActiveSlot& s = *active_[dec[b]];
                                if (!s.symbol_trie || !s.force_toks.empty()) return 0;
                                // W135-D: per-slot EMA backoff (self-protection).
                                if (s.w135d_trie_backoff_remaining > 0) {
                                    --s.w135d_trie_backoff_remaining;
                                    w134e::threeway_telemetry().trie_backoff_skips.fetch_add(1, std::memory_order_relaxed);
                                    return 0;
                                }
                                // W135-D: do not overwrite a high-confidence FastMTP draft.
                                if constexpr (requires(Backend& x) {
                                                  x.splice_engine().last_batch_draft_prob_valid(int{});
                                                  x.splice_engine().last_batch_draft_prob(int{});
                                              }) {
                                    const int slot_id = dec[b];
                                    auto& eng = backend_.splice_engine();
                                    if (eng.last_batch_draft_prob_valid(slot_id)) {
                                        const double mtp_p = static_cast<double>(eng.last_batch_draft_prob(slot_id));
                                        if (std::isfinite(mtp_p) && mtp_p >= w135d_mtp_prob_max) {
                                            w134e::threeway_telemetry().mtp_highconf_skips.fetch_add(1, std::memory_order_relaxed);
                                            return 0;
                                        }
                                    }
                                }
                                int32_t raw[w134e::kTrieMaxDraft] = {};
                                const int k_raw = s.symbol_trie->draft_continuation_raw(
                                    raw, old_k, w135d_min_conf, w135d_min_depth, w135d_min_count);
                                const int k_ok = apply_speculative_phase_barrier(raw, k_raw, s.think_open_id, s.think_close_id,
                                    s.eos_id, [&](int64_t t) { return t < 0 || t >= V || backend_.is_stop_token(t); });
                                for (int j = 0; j < k_ok; ++j) out[j] = raw[j];
                                return k_ok;
                            });
                        // Mirror b4_splice: without SpecDepth the MTP confidence no longer describes the draft.
                        if constexpr (requires(Backend& x) { x.splice_engine().clear_spliced_draft_prob(int{}); }) {
                            if (!specdepth_keep && fusion.rows_ok) {
                                auto& eng = backend_.splice_engine();
                                for (int b = 0; b < B; ++b)
                                    if (fusion.slot[b].source == w134e::DraftSource::Trie ||
                                        fusion.slot[b].source == w134e::DraftSource::TriePlusMtp)
                                        eng.clear_spliced_draft_prob(dec[b]);
                            }
                        }
                    }
                    // Wave-144-B (N92-H9B, default OFF): acceptance-gated hybrid fill. MTP ran (no
                    // K=0 certification), so for every slot whose V-Cache acceptance EMA beats its MTP
                    // EMA, replace the token ids of the EXACT MTP draft shape with the host draft.
                    // draft_k is never touched (M <= 12 and the graph key are unchanged) and every
                    // token still goes through the unchanged exact verify: TVD=0. Skipped on
                    // zero-sync steps (the packet is already on device), on the W136-B / W137-E /
                    // K=0 skip paths (no MTP shape to fill).
                    if (vcache_drafter_ && vcache_drafter_->hybrid_enabled() && B <= w143a::kSlots &&
                        !w136b_full_skip && !w137e_full_cover_skip && !w143a_k0_skip &&
                        !draft_res.zero_sync) {
                        int w144b_mtp_k[w143a::kSlots] = {};
                        int w144b_slot[w143a::kSlots] = {};
                        w143a::DraftDomain w144b_dom[w143a::kSlots] = {};
                        for (int b = 0; b < B; ++b) {
                            const ActiveSlot& s = *active_[dec[b]];
                            w144b_mtp_k[b] = draft_res.draft_k[b];
                            w144b_slot[b] = dec[b];
                            w144b_dom[b] = w144b::derive_domain(
                                s.lora_adapter,
                                s.grammar_hooks.active() || s.req.has_tools);
                        }
                        const w143a::VCacheGrammarDrafter::HybridPlan w144b_plan =
                            vcache_drafter_->evaluate_hybrid_fill(B, w144b_mtp_k, w144b_slot, w144b_dom);
                        for (int b = 0; b < B; ++b) {
                            if (!w144b_plan.use_vc[b] || w144b_plan.k[b] > draft_res.draft_k[b]) continue;
                            for (int j = 0; j < w144b_plan.k[b] && j < 4; ++j) {
                                draft_res.draft_ids[b][j] = w144b_plan.ids[b][j];
                            }
                            w144b_vc_filled[static_cast<size_t>(b)] = true;
                        }
                        w144b_hybrid_attr = true;  // every slot of this step is VC-filled or MTP
                    }
                    if (w143a_k0_skip) w144b_hybrid_attr = true;  // certified K=0 steps are V-Cache evidence
                    const bool pass_null_sp = step_plan.all_greedy && step_plan.shared_bans_ok;
                    ScopedGreedyBans ban_scope(backend_, pass_null_sp, step_plan.ban_a, step_plan.ban_b);
                    for (int b = 0; b < B; ++b) {
                        const int slot = dec[static_cast<size_t>(b)];
                        const ActiveSlot& s = *active_[static_cast<size_t>(slot)];
                        notify_slot_stop_tok(slot, guard_close(s)
                            ? static_cast<int32_t>(s.think_close_id) : -1);
                    }
                    v_res = backend_.forward_batch_verify(
                        // Wave-134-C: a zero-sync draft step carries no host draft ids -> hand off via nullptr
                        // (engine consumes the pending zero-sync slot published by draft_mtp_batch).
                        slot_ids.data(), step_toks.data(),
                        draft_res.zero_sync ? nullptr : draft_res.draft_ids,
                        draft_res.zero_sync ? nullptr : draft_res.draft_k,
                        suffix_lens.data(), mtp_suffix_lens.data(),
                        /*shared_prefix_len=*/0, B,
                        pass_null_sp ? nullptr : row_sp.data(),
                        /*want_topk_logprobs=*/false, /*top_logprobs_k=*/0);
                } catch (const std::exception& e) {
                    backend_.record_batch_failure();
                    for (int b = 0; b < B; ++b) {
                        finalize_slot(dec[static_cast<size_t>(b)], "stop", true, false, e.what());
                    }
                    return true;
                } catch (...) {
                    backend_.record_batch_failure();
                    for (int b = 0; b < B; ++b) {
                        finalize_slot(dec[static_cast<size_t>(b)], "stop", true, false,
                                      "hetero batch-mtp verify failed");
                    }
                    return true;
                }
                const double step_us = us_between(step_t0, Clock::now());
                int total_emitted = 0;
                const int emit_cap = b4_splice::enabled() ? 5 : 4;
                for (int b = 0; b < B; ++b) total_emitted += std::clamp(v_res.n_emitted[b], 1, emit_cap);
                bool counted_step = false;
                backend_.record_batch_success();
                backend_.record_batch_step(total_emitted, step_us);
                backend_.set_last_batch_mode(true, B);
                // Wave-135-C: on a zero-sync splice step the engine merged the suffix (device + post-sync,
                // legacy select() budget rule) and published the per-slot merged count; write it back so the
                // b4_splice::* stats below read exactly what legacy's mutated suffix.draft_k held.
                if (draft_res.zero_sync) {
                    for (int b = 0; b < B; ++b) splice.suffix.draft_k[b] = v_res.splice_k[b];
                }
                for (int b = 0; b < B; ++b) {
                    const int slot = dec[static_cast<size_t>(b)];
                    auto& ptr = active_[static_cast<size_t>(slot)];
                    if (!ptr) continue;
                    ActiveSlot& s = *ptr;
                    const int n_em = std::clamp(v_res.n_emitted[b], 1, emit_cap);
                    if (const int k = splice.suffix.draft_k[b]) {
                        if (!counted_step) {
                            ++b4_splice::steps;
                            if (splice.skip) ++b4_splice::skipped;
                            counted_step = true;
                        }
                        ++b4_splice::slots;
                        b4_splice::drafted += k;
                        b4_splice::accepted += std::clamp(v_res.n_accepted[b], 0, k);
                    }
                    if (fusion.rows_ok) {
                        w134e::record_acceptance(fusion, b, v_res.n_accepted[b]); // W134-E telemetry
                        // W135-D: per-slot EMA self-protection (online acceptance backoff).
                        const auto& fdec = fusion.slot[static_cast<size_t>(b)];
                        if (fdec.source == w134e::DraftSource::Trie || fdec.source == w134e::DraftSource::TriePlusMtp) {
                            const int drafted = std::max(0, fdec.trie_k);
                            const int accepted = std::clamp(v_res.n_accepted[b], 0, drafted);
                            const double sample = (drafted > 0)
                                ? (static_cast<double>(accepted) / static_cast<double>(drafted))
                                : 0.0;
                            constexpr double kAlpha = 0.15;
                            s.w135d_trie_acc_ema = kAlpha * sample + (1.0 - kAlpha) * s.w135d_trie_acc_ema;
                            s.w135d_trie_drafted_tokens += static_cast<uint32_t>(drafted);
                            if (s.w135d_trie_backoff_remaining == 0 &&
                                s.w135d_trie_drafted_tokens >= 12 &&
                                s.w135d_trie_acc_ema < w134e::threeway_ema_floor()) {
                                s.w135d_trie_backoff_remaining = 32;
                                s.w135d_trie_drafted_tokens = 0;
                                s.w135d_trie_acc_ema = 0.75; // clean recovery window after cooldown
                            }
                        }
                    }
                    // W137-B: zero-sync trie fusion telemetry (engine replayed the same decision helper).
                    if (draft_res.zero_sync && w137b_trie_armed) {
                        if (w137b_backoff_pending[b] && v_res.splice_k[b] < 2 && v_res.draft_k[b] > 0 &&
                            s.w135d_trie_backoff_remaining > 0) {
                            --s.w135d_trie_backoff_remaining;
                            w134e::threeway_telemetry().trie_backoff_skips.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (v_res.trie_mtp_highconf_skip[b]) {
                            w134e::threeway_telemetry().mtp_highconf_skips.fetch_add(1, std::memory_order_relaxed);
                        }
                        // WAVE-145-B: a row that carries a V-Cache / RCU host candidate was NOT filled by the
                        // SymbolTrie: keep its W134-E telemetry + W135-D backoff EMA out of that row.
                        if (v_res.trie_k[b] > 0 && !w145b_row_host[b]) {
                            const int drafted_t = static_cast<int>(v_res.trie_k[b]);
                            const int accepted_t = std::clamp(v_res.n_accepted[b], 0, drafted_t);
                            auto& tel = w134e::threeway_telemetry();
                            tel.trie_slots.fetch_add(1, std::memory_order_relaxed);
                            tel.trie_drafted.fetch_add(static_cast<uint64_t>(drafted_t), std::memory_order_relaxed);
                            tel.trie_accepted.fetch_add(static_cast<uint64_t>(accepted_t), std::memory_order_relaxed);
                            if (drafted_t < v_res.draft_k[b]) {
                                tel.trie_plus_mtp_slots.fetch_add(1, std::memory_order_relaxed);
                            }
                            // W135-D: per-slot EMA self-protection (online acceptance backoff) — identical to legacy.
                            const double sample_t = (drafted_t > 0)
                                ? (static_cast<double>(accepted_t) / static_cast<double>(drafted_t))
                                : 0.0;
                            constexpr double kAlphaT = 0.15;
                            s.w135d_trie_acc_ema = kAlphaT * sample_t + (1.0 - kAlphaT) * s.w135d_trie_acc_ema;
                            s.w135d_trie_drafted_tokens += static_cast<uint32_t>(drafted_t);
                            if (s.w135d_trie_backoff_remaining == 0 &&
                                s.w135d_trie_drafted_tokens >= 12 &&
                                s.w135d_trie_acc_ema < w134e::threeway_ema_floor()) {
                                s.w135d_trie_backoff_remaining = 32;
                                s.w135d_trie_drafted_tokens = 0;
                                s.w135d_trie_acc_ema = 0.75; // clean recovery window after cooldown
                            }
                        }
                    }
                    // WAVE-145-B: exact attribution of the zero-sync host (V-Cache / RCU) fusions. The
                    // engine reports trie_k[b] = host tokens it actually placed at the draft front; the
                    // candidate was [drafter base_k tokens][RCU tokens], so only the tail beyond base_k is
                    // credited to the RCU trie (its own W135-D-style acceptance EMA / backoff).
                    bool w145b_host_fused = false;
                    if (draft_res.zero_sync && w145b_row_host[b]) {
                        const int used = std::max(0, static_cast<int>(v_res.trie_k[b]));
                        if (used > 0) {
                            w145b_host_fused = true;
                            w144b_vc_filled[static_cast<size_t>(b)] = true;
                            const bool row_is_hybrid = w145b_hybrid_on && (!rcu_repo_trie_ || w145b_row_base_k[b] > 0);
                            if (row_is_hybrid) zs_hybrid_fused_rows_.fetch_add(1u, std::memory_order_relaxed);
                            if (rcu_repo_trie_ && w145b_row_rcu_k[b] > 0) {
                                if (!row_is_hybrid) rcu_repo_trie_->note_zs_fused(1);
                                const int rcu_used =
                                    std::clamp(used - w145b_row_base_k[b], 0, w145b_row_rcu_k[b]);
                                if (rcu_used > 0) {
                                    const int rcu_acc = std::clamp(
                                        v_res.n_accepted[b] - w145b_row_base_k[b], 0, rcu_used);
                                    rcu_repo_trie_->note_verify(slot, rcu_used, rcu_acc);
                                }
                            }
                        }
                    }
                    const int dk_r = std::max(0, draft_res.zero_sync ? v_res.draft_k[b] : draft_res.draft_k[b]); // W134-C: real n_emit from the Verify sync
                    // Wave-143-A: per-slot online acceptance EMA + certified-K=0 self-protection.
                    // This is the ONLY accountant: a rejection drops the slot back to K>=2 on the
                    // very next step and clears the consecutive-skip streak.
                    if (vcache_drafter_ && slot < w143a::kSlots) {
                        vcache_drafter_->note_verify(slot, dk_r, v_res.n_accepted[b], w143a_k0_skip);
                        // Wave-144-B: feed the two hybrid acceptance EMAs (p_vc / p_mtp) from the
                        // source that actually filled this slot. Only steps whose slots are all
                        // VC-or-MTP are attributable (skipped on splice/trie full-cover steps).
                        // WAVE-145-B: on zero-sync steps the host fill never ran (w144b_hybrid_attr stays
                        // false), so attribute HERE from the real verify counts whenever the zero-sync host
                        // channel is active: pure-MTP and host-filled rows are attributable, splice-merged
                        // and SymbolTrie-fused rows are not (same rule as the legacy host path).
                        const bool w145b_attr = draft_res.zero_sync && (w145b_zs_splice8 || w145b_zs_trie) &&
                                                v_res.splice_k[b] < 2 &&
                                                (w145b_row_host[b] || v_res.trie_k[b] == 0);
                        if (vcache_drafter_->hybrid_enabled() && (w144b_hybrid_attr || w145b_attr)) {
                            vcache_drafter_->note_hybrid_verify(
                                slot, dk_r, v_res.n_accepted[b],
                                w144b_vc_filled[static_cast<size_t>(b)] || w143a_k0_skip || w145b_host_fused);
                        }
                    }
                    if (slot_max_k[static_cast<size_t>(b)] > 0) {
                        const int n_acc = std::clamp(v_res.n_accepted[b], 0, dk_r);
                        w124::stats.verify(dk_r, n_acc);
                        s.spec_steps += 1;
                        s.spec_verified += static_cast<uint64_t>(dk_r);
                        s.spec_accepted += static_cast<uint64_t>(n_acc);
                        if (s.req.live_monitor && s.req.live_turn_seq > 0 && dk_r > 0) {
                            s.req.live_monitor->record_spec_step(
                                s.req.live_turn_seq,
                                static_cast<size_t>(dk_r),
                                static_cast<size_t>(n_acc));
                        }
                    }
                    s.suffix_len += n_em;
                    if (v_res.mtp_ok) {
                        s.mtp_suffix_len += n_em;
                    } else {
                        s.bmtp_live = false;
                    }
                    s.steps += 1;
                    s.observed_batch = std::max(s.observed_batch, B);
                    s.batch_size_sum += static_cast<uint64_t>(B);
                    s.batch_tok_sum += static_cast<uint64_t>(n_em);
                    s.batch_decode_us_sum += step_us;
                    if (!s.force_toks.empty()) {
                        int64_t tok = static_cast<int64_t>(v_res.emitted[b][0]);
                        bool is_forced = false;
                        if (s.force_pos < s.force_toks.size()) {
                            tok = s.force_toks[s.force_pos++];
                            is_forced = true;
                        }
                        if (s.force_pos >= s.force_toks.size()) {
                            s.force_toks.clear();
                            s.force_pos = 0;
                            s.in_think = false;
                            s.think_fired = true;
                            backend_.set_batch_slot_phase(slot, 2u);
                            notify_slot_decensor_think(slot, false);
                        }
                        s.pending_input = tok;
                        if (s.splice) s.splice->append(tok);
                        if (s.symbol_trie) s.symbol_trie->append(tok); // W134-E
                        publish_committed_token(slot, tok); // W143-A + WAVE-145-B RCU commit
                        s.just_closed_think = is_forced && tok == s.think_close_id;
                        if (!is_forced && tok >= 0 && tok < V) s.pen_counts[static_cast<int32_t>(tok)] += 1;
                        if (s.mailbox->try_push(tok, {})) {
                            s.emitted += 1;
                            if (s.emitted >= s.max_new) {
                                finalize_slot(slot, "length", false, false, {});
                                continue;
                            }
                            if (s.mailbox->full()) scheduler_.pause_slot(slot);
                        } else {
                            s.has_deferred = true;
                            s.deferred_tok = tok;
                            s.deferred_lp.reset();
                            s.finish_after_deferred = (s.emitted + 1 >= s.max_new);
                            scheduler_.pause_slot(slot);
                        }
                        continue;
                    }
                    bool slot_done_now = false;
                    int queued_now = 0;
                    for (int j = 0; j < n_em && !slot_done_now; ++j) {
                        const int64_t tok = v_res.emitted[b][j];
                        const bool is_quoted_think_close_cand =
                            s.think_enabled && s.in_think && s.think_close_id >= 0 &&
                            tok == s.think_close_id &&
                            s.quoted_close_guard.should_suppress_close();
                        if (s.persistent_enabled && !is_quoted_think_close_cand &&
                            s.persistent_ctrl.should_intercept(
                                s.in_think, tok, s.max_new - (s.emitted + queued_now), Clock::now(),
                                s.mailbox->abort_requested() || s.mailbox->stop_requested())) {
                            // GPU+host accept_k stop guard guarantees [/THINK] was never committed past j == n_em - 1.
                            if (s.req.persistent_tool_peek_enabled &&
                                s.persistent_ctrl.has_active_tools &&
                                s.tool_calls_id >= 0 &&
                                (s.max_new - (s.emitted + queued_now)) >= 2 &&
                                (slot_cap <= 0 || s.suffix_len + 2 <= slot_cap)) {
                                s.pending_persistent_tool_peek = true;
                            } else {
                                s.pending_persistent_cue_inject = true;
                            }
                            break;
                        }
                        if (backend_.is_stop_token(tok)) {
                            finalize_slot(slot, "stop", false, false, {});
                            slot_done_now = true;
                            break;
                        }
                        s.pending_input = tok;
                        if (s.splice) s.splice->append(tok);
                        if (s.symbol_trie) s.symbol_trie->append(tok); // W134-E
                        publish_committed_token(slot, tok); // W143-A + WAVE-145-B RCU commit
                        if (tok >= 0 && tok < V) s.pen_counts[static_cast<int32_t>(tok)] += 1;
                        const bool prev_in_think = s.in_think;
                        const bool suppressed_close = observe_slot_think_token(s, tok, /*is_forced=*/false);
                        if (s.in_think != prev_in_think) {
                            backend_.set_batch_slot_phase(slot, s.in_think ? 1u : 2u);
                            notify_slot_decensor_think(slot, s.in_think);
                        }
                        // W136-D: CONTRACT_13 conformal joint think-stopper (default OFF).
                        if (s.conformal_think_stop_enabled && s.in_think &&
                            tok != s.think_open_id && tok != s.think_close_id && !suppressed_close) {
                            const int w136d_acc = std::clamp(v_res.n_accepted[b], 0, dk_r);
                            const double draft_accept_alpha = (dk_r > 0)
                                ? (static_cast<double>(w136d_acc) / static_cast<double>(dk_r))
                                : 1.0;
                            // Spec path: derive H_min proxy from draft acceptance (no per-token top1 row).
                            // No-draft case uses conservative 10.0 bits (do not stop on missing signal).
                            const double entropy_bits = (dk_r > 0)
                                ? w136d_entropy_bits_from_top1(static_cast<float>(std::max(0.0, std::min(1.0, draft_accept_alpha))))
                                : 10.0;
                            w136d_conformal_feed_step(s, tok, entropy_bits, draft_accept_alpha);
                            if (s.conformal_think_force_close_pending && s.force_toks.empty()) {
                                const auto& seq = !s.early_close_toks.empty() ? s.early_close_toks : s.think_close_toks;
                                if (!seq.empty()) {
                                    s.force_toks = seq;
                                    s.force_pos = 0;
                                    s.conformal_think_force_close_pending = false;
                                }
                            }
                        }
                        if (s.persistent_enabled) {
                            const std::string piece = s.req.decode_one_fn
                                ? s.req.decode_one_fn(tok)
                                : std::string{};
                            if (!(suppressed_close && !s.in_think)) {
                                s.persistent_ctrl.observe_think_phase(s.in_think, piece);
                            }
                            if (s.in_think && tok != s.think_open_id && tok != s.think_close_id) {
                                s.persistent_ctrl.observe_think_token(tok, piece, s.think_open_id);
                                if (!piece.empty()) s.last_think_piece = piece;
                            }
                            if (j + 1 == n_em) {
                                if (s.force_toks.empty() &&
                                    s.persistent_ctrl.should_force_close_mid_think(s.in_think, Clock::now())) {
                                    const auto& seq = !s.early_close_toks.empty() ? s.early_close_toks : s.think_close_toks;
                                    if (!seq.empty()) {
                                        s.force_toks = seq;
                                        s.force_pos = 0;
                                    }
                                } else if (s.req.encode_fn &&
                                           s.persistent_ctrl.clock_reminder_due(s.in_think, s.last_think_piece, Clock::now())) {
                                    s.pending_persistent_clock_inject = true;
                                }
                            }
                        }
                        if (j + 1 == n_em && s.force_toks.empty() &&
                            s.think_enabled && s.in_think && s.think_limit >= 0 &&
                            s.think_used >= s.think_limit && !s.think_close_toks.empty()) {
                            s.force_toks = s.think_close_toks;
                            s.force_pos = 0;
                        }
                        const bool fin_after = (s.emitted + queued_now + 1 >= s.max_new);
                        if (s.pending_out_q.empty() && !s.has_deferred && s.mailbox->try_push(tok, {})) {
                            s.emitted += 1;
                            if (s.emitted >= s.max_new) {
                                finalize_slot(slot, "length", false, false, {});
                                slot_done_now = true;
                                break;
                            }
                            if (s.mailbox->full()) scheduler_.pause_slot(slot);
                        } else {
                            s.pending_out_q.push_back(PendingOut{tok, {}, fin_after});
                            ++queued_now;
                            scheduler_.pause_slot(slot);
                            if (fin_after) break;
                        }
                    }
                }
                return true;
            }
        }

        const bool use_all_greedy =
            opt_.b4_studio_turbo &&
            (step_plan.mode == b4_studio_turbo::B4BatchStepMode::PureDecodeAllGreedy) &&
            !any_lp;
        const auto step_t0 = Clock::now();
        try {
            ScopedGreedyBans ban_scope(backend_, use_all_greedy && step_plan.shared_bans_ok,
                                       step_plan.ban_a, step_plan.ban_b);
            backend_.forward_batch_decode(
                slot_ids.data(), step_toks.data(), suffix_lens.data(),
                /*shared_prefix_len=*/0, B,
                use_all_greedy, use_all_greedy ? nullptr : row_sp.data(),
                out_tokens.data(), any_lp);
        } catch (const std::exception& e) {
            backend_.record_batch_failure();
            for (int b = 0; b < B; ++b) {
                finalize_slot(dec[static_cast<size_t>(b)], "stop", true, false, e.what());
            }
            return true;
        } catch (...) {
            backend_.record_batch_failure();
            for (int b = 0; b < B; ++b) {
                finalize_slot(dec[static_cast<size_t>(b)], "stop", true, false,
                              "hetero batch decode failed");
            }
            return true;
        }
        const double step_us = us_between(step_t0, Clock::now());
        backend_.record_batch_success();
        backend_.record_batch_step(B, step_us);
        backend_.set_last_batch_mode(true, B);

        for (int b = 0; b < B; ++b) {
            const int slot = dec[static_cast<size_t>(b)];
            auto& ptr = active_[static_cast<size_t>(slot)];
            if (!ptr) continue;
            ActiveSlot& s = *ptr;
            s.suffix_len += 1;
            s.bmtp_live = false; // forward_batch_decode does not advance MTP KV rows
            s.steps += 1;
            s.observed_batch = std::max(s.observed_batch, B);
            s.batch_size_sum += static_cast<uint64_t>(B);
            s.batch_tok_sum += static_cast<uint64_t>(B);
            s.batch_decode_us_sum += step_us;

            int64_t tok = static_cast<int64_t>(out_tokens[static_cast<size_t>(b)]);
            bool is_forced_tok = false;
            std::shared_ptr<const TokenLogprobEntry> lp;

            // Unemitted-candidate replacement for per-slot force-close sequences:
            // preserves KV_IDs == Prompt + ConfirmedEmittedIDs strictly per slot.
            if (!s.force_toks.empty()) {
                if (s.force_pos < s.force_toks.size()) {
                    tok = s.force_toks[s.force_pos++];
                    is_forced_tok = true;
                }
                if (s.force_pos >= s.force_toks.size()) {
                    s.force_toks.clear();
                    s.force_pos = 0;
                    s.in_think = false;
                    s.think_fired = true;
                    backend_.set_batch_slot_phase(slot, 2u);
                    notify_slot_decensor_think(slot, false);
                }
            }

            if (!is_forced_tok &&
                s.early_exit.entropy_think_exit > 0.0f &&
                s.early_exit.eligible(s.in_think, s.think_used)) {
                const float* row = backend_.host_verify_logits_row(b);
                const float top1_p = compute_top1_prob_from_logits(row, V);
                if (top1_p >= 0.0f &&
                    s.early_exit.observe_top1_prob(s.in_think, s.think_used, top1_p) &&
                    tok != s.think_close_id && !s.early_close_toks.empty()) {
                    s.force_toks = s.early_close_toks;
                    s.force_pos = 0;
                    s.early_exit.reset();
                    tok = s.force_toks[s.force_pos++];
                    is_forced_tok = true;
                    if (s.force_pos >= s.force_toks.size()) {
                        s.force_toks.clear();
                        s.force_pos = 0;
                        s.in_think = false;
                        s.think_fired = true;
                        backend_.set_batch_slot_phase(slot, 2u);
                        notify_slot_decensor_think(slot, false);
                    }
                }
            }

            if (!is_forced_tok && opt_.batch_hugepage_and_unlock &&
                s.grammar_hooks.active() && s.grammar_hooks.should_mask()) {
                const uint32_t* gmask = s.grammar_hooks.current_mask();
                const float* row = backend_.host_verify_logits_row(b);
                if (gmask && row) {
                    const auto& gp = s.req.params;
                    batch_unlock::SlotGrammarSampleConfig gcfg{};
                    gcfg.temperature        = s.greedy ? 0.0f : gp.temperature;
                    gcfg.top_p              = s.greedy ? 1.0f : gp.top_p;
                    gcfg.min_p              = s.greedy ? 0.0f : gp.min_p;
                    gcfg.top_k              = s.greedy ? 0 : gp.top_k;
                    gcfg.repetition_penalty = gp.repetition_penalty;
                    gcfg.presence_penalty   = gp.presence_penalty;
                    gcfg.frequency_penalty  = gp.frequency_penalty;
                    gcfg.banned_tok         = s.banned_tok;
                    gcfg.banned_tok2        = s.banned_tok2;
                    gcfg.eos_id             = s.eos_id;
                    const auto& b_ids = step_bias_ids[static_cast<size_t>(b)].empty()
                        ? s.bias_ids : step_bias_ids[static_cast<size_t>(b)];
                    const auto& b_vals = step_bias_vals[static_cast<size_t>(b)].empty()
                        ? s.bias_vals : step_bias_vals[static_cast<size_t>(b)];
                    tok = static_cast<int64_t>(batch_unlock::apply_slot_grammar_mask_and_sample(
                        row, V, gmask, gcfg,
                        b_ids.empty() ? nullptr : b_ids.data(),
                        b_vals.empty() ? nullptr : b_vals.data(),
                        static_cast<int>(b_ids.size()),
                        &s.pen_counts, s.rng));
                    unlock_grammar_masked_steps_.fetch_add(1u, std::memory_order_relaxed);
                }
            }

            const bool is_quoted_think_close_cand =
                s.think_enabled && s.in_think && s.think_close_id >= 0 &&
                tok == s.think_close_id &&
                s.quoted_close_guard.should_suppress_close();
            if (!is_forced_tok && s.persistent_enabled &&
                !is_quoted_think_close_cand &&
                s.persistent_ctrl.should_intercept(
                    s.in_think, tok, s.max_new - s.emitted, Clock::now(),
                    s.mailbox->abort_requested() || s.mailbox->stop_requested())) {
                // Hold [/THINK] cleanly BEFORE feeding it into KV/GDP3 or emitting to SSE.
                if (s.req.persistent_tool_peek_enabled &&
                    s.persistent_ctrl.has_active_tools &&
                    s.tool_calls_id >= 0 &&
                    (s.max_new - s.emitted) >= 2 &&
                    (slot_cap <= 0 || s.suffix_len + 2 <= slot_cap)) {
                    s.pending_persistent_tool_peek = true;
                } else {
                    s.pending_persistent_cue_inject = true;
                }
                continue;
            }
            if (!is_forced_tok && backend_.is_stop_token(tok)) {
                finalize_slot(slot, "stop", false, false, {});
                continue;
            }
            const bool suppress_close_for_grammar =
                !is_forced_tok && s.think_enabled && s.think_close_id >= 0 &&
                tok == s.think_close_id &&
                ((s.in_think && s.quoted_close_guard.should_suppress_close()) ||
                 (!s.in_think && s.quoted_close_guard.should_suppress_stray_close()));
            if (!suppress_close_for_grammar && opt_.batch_hugepage_and_unlock &&
                s.grammar_hooks.active() && s.grammar_hooks.observe) {
                s.grammar_hooks.observe(tok);
            }
            if (!is_forced_tok && s.req.params.return_logprobs) {
                const float* row = backend_.host_verify_logits_row(b);
                if (row) {
                    auto e = std::make_shared<TokenLogprobEntry>(compute_token_logprob_host(
                        row, V, tok, s.req.params.top_logprobs,
                        [](int64_t) { return std::string(); }));
                    lp = std::move(e);
                }
            }
            s.pending_input = tok;
            if (s.splice) s.splice->append(tok);
            if (s.symbol_trie) s.symbol_trie->append(tok); // W134-E
            publish_committed_token(slot, tok); // W143-A + WAVE-145-B RCU commit
            if (!is_forced_tok && tok >= 0 && tok < V) {
                s.pen_counts[static_cast<int32_t>(tok)] += 1;
            }
            const bool prev_in_think = s.in_think;
            const bool suppressed_close = observe_slot_think_token(s, tok, is_forced_tok);
            if (!is_forced_tok && s.in_think != prev_in_think) {
                backend_.set_batch_slot_phase(slot, s.in_think ? 1u : 2u);
                notify_slot_decensor_think(slot, s.in_think);
            }
            // W136-D: CONTRACT_13 conformal joint think-stopper (default OFF).
            // Feed each committed think-content token (not open/close/forced).
            if (!is_forced_tok && s.conformal_think_stop_enabled && s.in_think &&
                tok != s.think_open_id && tok != s.think_close_id && !suppressed_close) {
                const float* logits_row = backend_.host_verify_logits_row(b);
                const float top1_p = compute_top1_prob_from_logits(logits_row, V);
                const double entropy_bits = w136d_entropy_bits_from_top1(top1_p);
                // Scalar path: no draft speculation => acceptance alpha is 1.0.
                w136d_conformal_feed_step(s, tok, entropy_bits, /*draft_accept_alpha=*/1.0);
                if (s.conformal_think_force_close_pending && s.force_toks.empty()) {
                    const auto& seq = !s.early_close_toks.empty() ? s.early_close_toks : s.think_close_toks;
                    if (!seq.empty()) {
                        s.force_toks = seq;
                        s.force_pos = 0;
                        s.conformal_think_force_close_pending = false;
                    }
                }
            }
            if (!is_forced_tok && s.persistent_enabled) {
                const std::string piece = s.req.decode_one_fn
                    ? s.req.decode_one_fn(tok)
                    : std::string{};
                if (!(suppressed_close && !s.in_think)) {
                    s.persistent_ctrl.observe_think_phase(s.in_think, piece);
                }
                if (s.in_think && tok != s.think_open_id && tok != s.think_close_id) {
                    s.persistent_ctrl.observe_think_token(tok, piece, s.think_open_id);
                    if (!piece.empty()) s.last_think_piece = piece;
                }
                if (s.force_toks.empty() &&
                    s.persistent_ctrl.should_force_close_mid_think(s.in_think, Clock::now())) {
                    const auto& seq = !s.early_close_toks.empty() ? s.early_close_toks : s.think_close_toks;
                    if (!seq.empty()) {
                        s.force_toks = seq;
                        s.force_pos = 0;
                    }
                } else if (s.req.encode_fn &&
                           s.persistent_ctrl.clock_reminder_due(s.in_think, s.last_think_piece, Clock::now())) {
                    s.pending_persistent_clock_inject = true;
                }
            }
            if (!is_forced_tok && s.force_toks.empty() &&
                s.think_enabled && s.in_think && s.think_limit >= 0 &&
                s.think_used >= s.think_limit && !s.think_close_toks.empty()) {
                s.force_toks = s.think_close_toks;
                s.force_pos = 0;
            }
            if (s.mailbox->try_push(tok, lp)) {
                s.emitted += 1;
                if (s.emitted >= s.max_new) {
                    finalize_slot(slot, "length", false, false, {});
                    continue;
                }
                if (s.mailbox->full()) scheduler_.pause_slot(slot);
            } else {
                s.has_deferred = true;
                s.deferred_tok = tok;
                s.deferred_lp = std::move(lp);
                s.finish_after_deferred = (s.emitted + 1 >= s.max_new);
                scheduler_.pause_slot(slot);
            }
        }
        return true;
    }

    void preempt_background_for_gate() {
        for (int slot = 0; slot < HeteroBatchScheduler::kMaxSlots; ++slot) {
            auto& ptr = active_[static_cast<size_t>(slot)];
            if (!ptr) continue;
            if (scheduler_.slot_priority(slot) == RequestPriority::Background) {
                finalize_slot(slot, "stop", true, true, {});
            }
        }
        // Requeue ALL unadmitted jobs back into pending_ so none are stranded when yielding the lease.
        std::deque<Pending> requeue;
        for (auto& kv : jobs_) {
            requeue.push_back(std::move(kv.second));
        }
        jobs_.clear();
        scheduler_.reset();
        if (opt_.batch_shared_cow_prefix) {
            cow_tree_.clear();
            sync_cow_stats();
        }
        if (cow_fsm_active()) { // WAVE-145-B
            cow_fsm_.clear();
            sync_cow_fsm_stats();
        }
        refresh_active_count();
        if (!requeue.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            waiting_jobs_snapshot_.clear();
            while (!requeue.empty()) {
                pending_.push_front(std::move(requeue.back()));
                requeue.pop_back();
            }
        } else {
            publish_waiting_jobs();
        }
    }

    void cleanup_on_stop() {
        for (int slot = 0; slot < HeteroBatchScheduler::kMaxSlots; ++slot) {
            if (active_[static_cast<size_t>(slot)]) {
                finalize_slot(slot, "stop", true, false, "server stopping", /*reset_hw=*/false);
            }
        }
        jobs_.clear();
        scheduler_.reset();
        if (opt_.batch_shared_cow_prefix) {
            cow_tree_.clear();
            sync_cow_stats();
        }
        if (cow_fsm_active()) { // WAVE-145-B
            cow_fsm_.clear();
            sync_cow_fsm_stats();
        }
        refresh_active_count();
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& mb : live_mailboxes_) {
            if (!mb || mb->finished()) continue;
            HeteroFinishInfo fi;
            fi.finish_reason = "stop";
            fi.aborted = true;
            fi.error = "server stopping";
            mb->set_finished(std::move(fi));
        }
        live_mailboxes_.clear();
        pending_.clear();
        waiting_jobs_snapshot_.clear();
        lora_cohort_guard_.reset();
    }

    bool should_drain_all_prefills() const noexcept {
        if (!opt_.b4_studio_turbo) return false;
        const bool bmtp_on = (backend_bmtp_max_k() > 0);
        int ready_dec = 0;
        for (int slot = 0; slot < opt_.max_slots; ++slot) {
            if (scheduler_.slot_phase(slot) != HeteroBatchScheduler::Phase::Decoding) continue;
            const auto& ptr = active_[static_cast<size_t>(slot)];
            if (!ptr) continue;
            const ActiveSlot& s = *ptr;
            if (!s.prefill_done || s.has_deferred || !s.pending_out_q.empty() ||
                s.pending_persistent_tool_peek || s.pending_persistent_cue_inject ||
                s.pending_persistent_clock_inject || s.mailbox->full() ||
                s.mailbox->abort_requested() || s.mailbox->stop_requested()) {
                continue;
            }
            if (bmtp_on) {
                const auto& p = s.req.params;
                const bool has_pen =
                    (std::fabs(p.repetition_penalty - 1.0f) > 1e-5f) ||
                    (std::fabs(p.presence_penalty) > 1e-5f) ||
                    (std::fabs(p.frequency_penalty) > 1e-5f);
                const bool need_ee =
                    s.early_exit.entropy_think_exit > 0.0f &&
                    s.early_exit.eligible(s.in_think, s.think_used);
                const bool need_gram =
                    opt_.batch_hugepage_and_unlock && s.grammar_hooks.active() && s.grammar_hooks.should_mask();
                if (!s.bmtp_live || has_pen || p.return_logprobs || need_ee || need_gram) {
                    return true;
                }
            }
            ++ready_dec;
        }
        // Cold start (0 -> B): drain all admitted prefills so the full coalesced cohort enters
        // step 1 together (no wasted B=1/B=2 ramp-up and no bmtp_live poisoning).
        // With Batch-MTP active, also drain when ready_dec == 1; once >= 2 live BMTP slots are
        // streaming, interleave one prefill per decode step so burst arrivals never freeze SSE.
        return bmtp_on ? (ready_dec < 2) : (ready_dec == 0);
    }

    void run_loop() {
        backend_.on_worker_thread_init();
        for (;;) {
            if (stop_.load(std::memory_order_acquire)) break;
            if (starvation_paused()) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, std::chrono::milliseconds(2));
                continue;
            }
            RequestPriority batch_prio = RequestPriority::Background;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (stop_.load(std::memory_order_acquire)) break;
                if (pending_.empty()) {
                    cv_.wait(lk, [this]() {
                        return stop_.load(std::memory_order_acquire) || !pending_.empty() || !jobs_.empty();
                    });
                }
                const int ms = resolve_coalesce_ms();
                double batch_coalesce_window_wait_ms = 0.0;
                if (ms > 0 && !pending_.empty() &&
                    pending_.size() < static_cast<size_t>(opt_.max_slots)) {
                    auto all_dead = [&]() noexcept {
                        for (const auto& p : pending_) {
                            if (p.mailbox && !p.mailbox->abort_requested() && !p.mailbox->stop_requested()) {
                                return false;
                            }
                        }
                        return true;
                    };
                    if (!all_dead()) {
                        const auto window_start_tp = Clock::now();
                        cv_.wait_until(lk, pending_.front().enq_tp + std::chrono::milliseconds(ms), [this, &all_dead]() {
                            return stop_.load(std::memory_order_acquire) ||
                                   pending_.size() >= static_cast<size_t>(opt_.max_slots) ||
                                   all_dead();
                        });
                        batch_coalesce_window_wait_ms = ms_between(window_start_tp, Clock::now());
                    }
                }
                if (stop_.load(std::memory_order_acquire)) break;
                const auto wait_done_tp = Clock::now();
                for (auto& p : pending_) {
                    p.coalesce_wait_ms = ms_between(p.enq_tp, wait_done_tp); // total queue wait (backward compat)
                    p.coalesce_window_wait_ms = batch_coalesce_window_wait_ms; // actual coalesce window sleep
                    if (static_cast<int>(p.req.params.priority) < static_cast<int>(batch_prio)) {
                        batch_prio = p.req.params.priority;
                    }
                }
            }
            if (stop_.load(std::memory_order_acquire)) break;

            // `bg_preempted` MUST outlive `lease`.
            std::atomic<bool> bg_preempted{false};
            const auto lease_tp0 = Clock::now();
            auto lease = backend_.acquire_lease(
                batch_prio,
                [this]() { return stop_.load(std::memory_order_acquire); },
                &bg_preempted);
            if (!lease) {
                if (stop_.load(std::memory_order_acquire)) break;
                continue;
            }
            batch_lease_queue_ms_ = ms_between(lease_tp0, Clock::now());

            take_pending_snapshot(/*stamp_wait_from_enqueue=*/false);
            while (!stop_.load(std::memory_order_acquire) && (!jobs_.empty() || any_active())) {
                if (starvation_paused() && !any_active()) break;
                auto* wake = resume_wake_->progress.get();
                const auto seen = wake ? wake->snapshot() : 0;
                if (bg_preempted.load(std::memory_order_acquire)) {
                    preempt_background_for_gate();
                    break;
                }
                // Staggered continuous join: pull compatible arrivals while active slots run.
                if (opt_.studio_mode) {
                    take_pending_snapshot(/*stamp_wait_from_enqueue=*/true);
                }
                // Reclaim finished/aborted/backpressure-ready slots before admitting so queued
                // requests refill freed slots on the SAME tick with zero B=3 dip.
                bool progress = service_slots();
                if (admit_slots()) progress = true;
                if (stop_.load(std::memory_order_acquire)) break;
                // W110-C / W112-A: mixed resident cohorts disable shared-prefix CoW ONLY when
                // prefilling slots actually use divergent adapters (homogeneous cohorts keep CoW!).
                // A CoW plan owns whole ranges and cannot resume a partially filled slot, so the
                // static planner stays vetoed under interleave / superbatch. WAVE-145-B (N96-H41A):
                // with NEFON_BATCH_COW_INTERLEAVE_FSM=1 the guarded 4-state FSM inside
                // process_one_prefill() provides the interleave-safe sharing instead (attach only to
                // SEALED_RO / SHARED blocks of a still-prefilling slot at its exact cursor).
                if (!opt_.interleave_tokens && !opt_.prefill_superbatch && opt_.batch_shared_cow_prefix &&
                    (!opt_.mixed_resident_lora || prefilling_slots_homogeneous_lora())) {
                    while (!stop_.load(std::memory_order_acquire) && process_prefill_batch_cow()) {
                        progress = true;
                    }
                }
                if (!opt_.interleave_tokens && should_drain_all_prefills()) {
                    while (!stop_.load(std::memory_order_acquire) && process_one_prefill()) {
                        progress = true;
                    }
                } else {
                    if (process_one_prefill()) progress = true;
                }
                if (process_persistent_slot_actions()) progress = true;
                if (process_decode_step()) progress = true;
                if (service_slots()) progress = true;
                if (opt_.studio_mode) {
                    take_pending_snapshot(/*stamp_wait_from_enqueue=*/true);
                    if (admit_slots()) progress = true;
                }
                if (!progress) {
                    if (wake) {
                        wake->wait(seen, stop_);
                        continue;
                    }
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait_for(lk, std::chrono::milliseconds(2), [this]() {
                        return stop_.load(std::memory_order_acquire) || !pending_.empty();
                    });
                }
            }
            backend_.invalidate_live_exact();
            try {
                backend_.reset_sequence();
                rearm_hot_vram_on_drain(); // W110-C: sticky hot-VRAM re-arm once the runner drains
            } catch (const std::exception&) {
                // Record transient failure via circuit breaker; NEVER permanently kill the runner.
                backend_.record_batch_failure();
                backend_.clear_session_on_error();
            } catch (...) {
                backend_.record_batch_failure();
                backend_.clear_session_on_error();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (pending_.empty()) lora_phase_locked_ = false;
            }
        }
        cleanup_on_stop();
    }
};

// W29-4: DeepConf-CB4 + Self-Certainty timings (omitted entirely when inactive so the
// default response JSON stays byte-identical to the pre-W29-4 baseline).
inline void append_deepconf_timings_json(nlohmann::json& timings, const NemoChonkGenResult& res) {
    if (!res.deepconf_active) return;
    auto finite_or_null = [](double v) -> nlohmann::json {
        return std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(nullptr);
    };
    timings["deepconf_group_conf"] = finite_or_null(res.deepconf_group_conf);
    timings["deepconf_lowest_group_conf"] = finite_or_null(res.deepconf_lowest_group_conf);
    timings["deepconf_tail_conf"] = finite_or_null(res.deepconf_tail_conf);
    timings["deepconf_self_certainty"] = finite_or_null(res.deepconf_self_certainty);
    timings["deepconf_mean_entropy"] = finite_or_null(res.deepconf_mean_entropy);
    timings["deepconf_pruned"] = res.deepconf_pruned;
}

class NemoChonkHttpServer {
public:
    NemoChonkHttpServer(NemoChonkEngine& engine,
                        const TekkenTokenizer& tok,
                        const ServerConfig& cfg,
                        std::string session_file = {},
                        int mtp_draft_k = 0);
    ~NemoChonkHttpServer();

    NemoChonkHttpServer(const NemoChonkHttpServer&) = delete;
    NemoChonkHttpServer& operator=(const NemoChonkHttpServer&) = delete;

    void run();
    void stop();

    // Queries cudaMemGetInfo ONLY at safe idle boundaries (startup before listen,
    // or engine thread after work finishes while TurnGate is still held and busy_ == false).
    // NEVER call from HTTP GET or SSE worker threads.
    void refresh_vram_snapshot() noexcept;
    CachedVramSnapshot cached_vram_snapshot() const noexcept {
        return decode_cached_vram(
            cached_vram_free_bytes_.load(std::memory_order_relaxed),
            cached_vram_total_bytes_.load(std::memory_order_relaxed));
    }

    // Runtime setter/getter for server-level pinned Slot-2 LoRA adapter (Sprint C /api/config hook).
    void set_pinned_lora(const std::string& name) {
        std::lock_guard<std::mutex> cfg_lk(cfg_mut_mtx_);
        {
            std::lock_guard<std::mutex> lk(pinned_lora_mtx_);
            pinned_lora_ = name;
        }
        auto rc = *rt_cfg_.load();
        rc.pinned_lora = name;
        rt_cfg_.store(std::move(rc));
    }
    std::string pinned_lora() const {
        std::lock_guard<std::mutex> lk(pinned_lora_mtx_);
        return pinned_lora_;
    }

    static bool guest_preempt_enabled() noexcept {
        const char* v = hf::env::get("NEFON_GUEST_PREEMPT");
        if (!v || v[0] == '\0') return false;
        return std::string(v) == "1" || std::string(v) == "true" || std::string(v) == "on";
    }

    static bool toolwait_preempt_enabled() noexcept {
        const char* v = hf::env::get("NEFON_TOOLWAIT_PREEMPT");
        if (!v || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
    }

    static uint64_t toolwait_ttl_ms_from_env() noexcept {
        const char* v = hf::env::get("NEFON_TOOLWAIT_TTL_MS");
        if (!v || v[0] == '\0') return kDefaultToolWaitTtlMs;
        char* end = nullptr;
        const unsigned long long ms = std::strtoull(v, &end, 10);
        if (end == v || ms == 0) return kDefaultToolWaitTtlMs;
        return static_cast<uint64_t>(std::clamp<unsigned long long>(ms, 1000ULL, 300000ULL));
    }

    static bool warm_chunk_preempt_enabled() noexcept {
        const char* v = hf::env::get("NEFON_WARM_CHUNK_PREEMPT");
        if (!v || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
    }

    static uint64_t scheduler_now_ms() noexcept {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    ToolWaitArbitrator::Status tool_wait_status() const noexcept {
        return tool_wait_arb_.status(scheduler_now_ms());
    }

    bool is_tool_wait_hot() const noexcept {
        return tool_wait_arb_.status(scheduler_now_ms()).tool_wait_hot;
    }

    void record_tool_wait_finish(uint64_t rid, std::string_view finish_reason) {
        std::string sess_key;
        bool was_guest = false;
        {
            std::lock_guard<std::mutex> lk(last_turn_sess_mtx_);
            auto it = last_turn_sess_.find(rid);
            if (it == last_turn_sess_.end()) return;
            sess_key = std::move(it->second.first);
            was_guest = it->second.second;
            last_turn_sess_.erase(it);
        }
        if (was_guest || !toolwait_preempt_enabled() || !is_tool_call_finish_reason(finish_reason)) {
            return;
        }
        (void)tool_wait_arb_.promote_to_tool_wait(sess_key, scheduler_now_ms(), toolwait_ttl_ms_from_env());
    }

    // Preemptible prefills (exposed for unit tests): /api/warm yields when any real request waits.
    static bool should_yield_prefill(bool stop_requested, int waiting_real_requests, bool conn_closed) noexcept {
        return stop_requested || waiting_real_requests > 0 || conn_closed;
    }

    static bool should_preempt_warm(bool stop_requested, int waiting_real_requests, bool conn_closed) noexcept {
        return should_yield_prefill(stop_requested, waiting_real_requests, conn_closed);
    }

    // Astra #11: generate must not reuse warm's waiting_real_requests_ (counts Background jobs and parked
    // cohort peers). The gate's preempt flag is the exact signal: set when a High/Normal waiter arrives.
    static bool should_yield_generate(bool stop_requested, bool gate_preempted, bool conn_closed) noexcept {
        return stop_requested || gate_preempted || conn_closed;
    }

    static bool background_chunk_yield_enabled() noexcept {
        const char* v = hf::env::get("NEFON_BG_CHUNK_YIELD");
        if (!v || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
    }

    // Background prefills observe their cancel check only at chunk boundaries, so a yield keeps the
    // committed prefix instead of tripping the mid-chunk reset in eval_prefill.
    static bool prefill_boundary_cancel_only(RequestPriority prio) noexcept {
        return prio == RequestPriority::Background && background_chunk_yield_enabled();
    }

    struct EffortResolution {
        std::string effective_effort;
        std::string header_value;
        int cap_think_budget = 0; // > 0 forces immediate ThinkBudget cap (e.g. 768 for "low")
    };

    idle_gap::IdleGapScheduler& idle_gap_scheduler() noexcept { return idle_gap_scheduler_; }
    perf_audit::AuditReport build_perf_audit_report() const;

private:
    EffortResolution resolve_effort_for_request(
        const nlohmann::json& messages,
        const nlohmann::json& tools,
        ChatEncodeOptions& copts,
        int max_tokens,
        const std::string& eff_norm,
        const RuntimeConfig* rc = nullptr,
        std::optional<EffortSwitchMode> mode_override = std::nullopt,
        const std::string* vision_sentinel_prefix = nullptr,
        const std::vector<opticpak::OpticPakEncodedImage>* vision_enc_imgs = nullptr,
        bool persistent_mode = false);
    std::shared_ptr<const GrammarVocabIndex> ensure_grammar_vocab();
    std::shared_ptr<const std::array<std::uint16_t, ::nefon::bp3::kVocabSize>> ensure_bp3_lut();
    const std::vector<int32_t>& ensure_nowait_tokens();
    void log_mult_kv_shadow(uint64_t rid, const int64_t* ids, size_t n, size_t prefix_hit);

    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        const NemoChonkGenParams& params,
        const std::vector<int64_t>& gen_ids,
        uint64_t& rng_state,
        int32_t banned_tok = -1,
        int32_t banned_tok2 = -1,
        const uint32_t* grammar_mask = nullptr) const;

    NemoChonkGenResult run_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const NemoChonkGenParams& params,
        const nlohmann::json& tools,
        const std::string& forced_tool_name,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream,
        const std::function<bool()>& cancel_check = nullptr,
        const std::function<bool(size_t)>& on_prefill_done = nullptr,
        uint64_t live_turn_seq = 0,
        const std::shared_ptr<const RuntimeConfig>& rc = nullptr,
        const std::string& client_name = {},
        const std::function<void(const TokenLogprobEntry&)>& on_logprob = nullptr);

    NemoChonkWarmResult run_prefill_only(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        RequestPriority prio,
        const std::vector<int>& cache_breakpoints,
        const std::function<bool()>& cancel_check = nullptr,
        const std::string& lora_adapter = {},
        int lora_phase_override = -1,
        const std::shared_ptr<const omni::EmbedOverrideTable>& mm_overrides = nullptr);

    NemoChonkGenResult run_generation_impl(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const NemoChonkGenParams& params,
        const nlohmann::json& tools,
        const std::string& forced_tool_name,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream,
        const std::function<bool()>& cancel_check,
        const std::function<bool(size_t)>& on_prefill_done,
        uint64_t live_turn_seq,
        const std::shared_ptr<const RuntimeConfig>& rc,
        const std::string& client_name,
        const std::function<void(const TokenLogprobEntry&)>& on_logprob,
        bool allow_coalesce);

    bool batch_coalesce_active() const;
    int batch_cohort_cap() const noexcept;
    void run_cohort_batch(const std::vector<BatchCoalesceJob*>& members,
                          std::chrono::steady_clock::time_point cohort_close_tp);
    // Wave-48B: opt-in heterogeneous continuous batching. Returns true when the
    // request was handled by the runner (eligible and submitted); false leaves
    // the legacy solo/cohort path completely untouched.
    class HeteroBatchRunner;
    bool try_run_hetero_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const NemoChonkGenParams& params,
        const nlohmann::json& tools,
        const std::string& forced_tool_name,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream,
        const std::function<bool()>& cancel_check,
        const std::function<bool(size_t)>& on_prefill_done,
        uint64_t live_turn_seq,
        const std::shared_ptr<const RuntimeConfig>& rc,
        const std::string& client_name,
        const std::function<void(const TokenLogprobEntry&)>& on_logprob,
        NemoChonkGenResult& out,
        std::string* out_reject_reason = nullptr);
    void stop_hetero_batch_runner();
    std::shared_ptr<HeteroBatchRunner> ensure_hetero_batch_runner();
    std::vector<LiveSessionMonitor::QueuedRequestInfo> collect_queued_snapshot() const;
    void record_batch_row_stats(const BatchCoalesceJob& job,
                                const NemoChonkGenResult& res,
                                size_t actual_reused,
                                bool count_prefill_time);
    bool live_exact_reusable(const std::vector<int64_t>& prompt_ids, const NemoChonkGenParams& params);
    void live_exact_record(const std::vector<int64_t>& prompt_ids, bool expect_think, const NemoChonkGenParams& params);
    void live_exact_clear();

    int effective_max_ctx() const;
    // Wave-60A: sequence length for live progress views. cur_pos waits for the whole prefill, so while a
    // prefill is in flight the engine's per-~2K-chunk prefill_done_toks() lifts it (0 overhead: atomics).
    size_t live_progress_seq_len() const;
    void save_clm_tier1_on_shutdown();
    struct ClmIngestJob {
        uint8_t scope_id = 0;
        std::string path;
        std::string rev;
        std::vector<int32_t> raw_tokens;
        std::vector<int32_t> esc_tokens;
    };

    void start_clm_save_worker();
    void stop_clm_save_worker();
    void start_opticpak_warmup();
    void stop_opticpak_warmup();
    void trigger_clm_async_save();
    bool enqueue_clm_ingest_jobs(std::vector<ClmIngestJob> jobs, bool* shutting_down = nullptr);
    void process_clm_ingest_job(ClmIngestJob& job);

    NemoChonkEngine& engine_;
    const TekkenTokenizer& tok_;
    Mistral5ChatEncoder chat_;
    ServerConfig cfg_;
    std::string session_file_;
    int mtp_draft_k_ = 3;
    PriorityTurnGate turn_gate_;
    std::atomic<int> waiting_real_requests_{0};
    BatchCohortRegistry batch_cohorts_;
    BatchCircuitBreaker batch_circuit_breaker_{3, 5000, 60000};
    BatchTelemetryCounters batch_telemetry_;
    std::atomic<bool> last_expect_think_{false};
    mutable std::mutex live_exact_mtx_;
    bool live_exact_valid_ = false;
    std::vector<int64_t> live_exact_tokens_;
    std::vector<float> live_exact_logits_;
    std::string live_exact_lora_name_;
    LoRAPhaseGate live_exact_lora_phase_ = LoRAPhaseGate::All;
    Hash128 live_exact_decensor_{};
    int live_exact_ring_slot_ = 0;
    bool live_exact_expect_think_ = false;
    // Wave-56 Phase-A: media identity of the recorded logits; token-only reuse never crosses a media change.
    Hash128 live_exact_media_identity_{};
    bool live_exact_has_media_ = false;
    // Wave-81 Astra §5.1: canonical V4 effort tier + skip state so live exact-logit hits never cross tiers.
    hf::nemochonk::v4_nested::V4EffortTier live_exact_v4_tier_ = hf::nemochonk::v4_nested::V4EffortTier::Medium;
    bool live_exact_v4_skip_ = false;
    mutable std::mutex pinned_lora_mtx_;
    std::string pinned_lora_;
    std::atomic<float> slot0_saved_alpha_{1.0f};
    EffortLog effort_log_;
    std::string effort_log_path_;

    std::unique_ptr<ClmSidecar> clm_;
    ClmControlDenylist clm_denylist_;
    std::atomic<uint64_t> clm_draft_hits_{0};
    std::atomic<uint64_t> clm_draft_accepts_{0};
    std::atomic<uint64_t> clm_residual_fires_{0};
    std::atomic<uint64_t> clm_ingest_replaced_{0};
    std::atomic<int> clm_requests_since_save_{0};
    std::atomic<bool> clm_saved_on_stop_{false};
    bool clm_save_disabled_ = false;
    CostBasedDraftPlanner evict_planner_; // P2-4: persists learned costs across requests (turn_gate_ serialized)
    ClmWorkspaceIngestTracker clm_ingest_tracker_;
    std::mutex clm_save_mtx_;
    std::condition_variable clm_save_cv_;
    bool clm_save_pending_ = false;
    bool clm_save_stop_ = false;
    std::deque<ClmIngestJob> clm_ingest_queue_;
    std::thread clm_save_thread_;

    mutable std::mutex cfg_mut_mtx_;
    RuntimeConfigStore rt_cfg_;
    mutable ToolWaitArbitrator tool_wait_arb_;
    std::mutex last_turn_sess_mtx_;
    std::unordered_map<uint64_t, std::pair<std::string, bool>> last_turn_sess_;
    mutable std::mutex recent_effort_mtx_;
    std::unordered_map<uint64_t, std::string> recent_efforts_;
    std::atomic<uint64_t> active_ctl_{0};      // (turn_seq << 2) | bits (1=abort, 2=close_think)
    std::atomic<uint64_t> active_turn_seq_{0};
    std::atomic<int> sse_viewers_{0};

    std::once_flag grammar_vocab_once_;
    std::shared_ptr<const GrammarVocabIndex> grammar_vocab_;
    // Wave-143-A (default OFF): one CCD0-pinned drafter shared by all 4 slots, so repo symbols
    // indexed by one pi agent accelerate the others. It holds a non-owning pointer into
    // grammar_vocab_->token_bytes, which the shared_ptr above keeps alive for the server.
    std::once_flag vcache_arm_once_;
    std::unique_ptr<w143a::VCacheGrammarDrafter> vcache_drafter_;
    void vcache_drafter_arm();
    // WAVE-145-B (default OFF): CCD0 EPOCH_TAGGED_RCU shared repo suffix-trie bridge, armed once
    // under the same call_once as the drafter. Fail-closed: never armed unless the exact 96 MiB L3
    // budget planner accepts the 48 MiB DELTA_10% request. The runner holds a non-owning pointer.
    std::unique_ptr<w144e::RcuRepoTrieBridge> rcu_repo_trie_;
    void rcu_repo_trie_arm();
    const bool b4_vcache_shared_rcu_trie_enabled_{parse_b4_vcache_shared_rcu_trie_env()};
    const bool batch_cow_interleave_fsm_enabled_{parse_batch_cow_interleave_fsm_env()};
    std::once_flag bp3_lut_once_;
    std::shared_ptr<const std::array<std::uint16_t, ::nefon::bp3::kVocabSize>> bp3_lut_;
    std::once_flag nowait_tokens_once_;
    std::vector<int32_t> nowait_tokens_;
    // Wave-77B: NEFON_MULT_KV_SHADOW=1 opt-in token-repeat shadow telemetry (default OFF = zero overhead).
    MultKvShadowTelemetry mult_kv_shadow_{false};
    // Wave-92 Part A: Entropy-Coupled-SpecDepth policy & route counters (default OFF, 0 B VRAM).
    specdepth::SpecDepthPolicy specdepth_policy_{};
    // Wave-95 Part B: Invention AB Dual-Knob Compute Allocator (default OFF, 0 B VRAM).
    dual_knob::DualKnobLoadedPolicy dual_knob_policy_{};
    std::atomic<uint64_t> specdepth_easy_rounds_{0};
    std::atomic<uint64_t> specdepth_med_rounds_{0};
    std::atomic<uint64_t> specdepth_hard_m4_rounds_{0};
    std::atomic<uint64_t> specdepth_hard_m1_rounds_{0};

    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> cancelled_{0};
    std::atomic<uint64_t> zero_output_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_prefix_hit_tokens_{0};
    std::atomic<uint64_t> total_output_tokens_{0};
    std::atomic<uint64_t> total_reasoning_tokens_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> total_decode_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_verified_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_m1_steps_{0};
    std::atomic<uint64_t> total_think_forced_{0};
    std::atomic<uint64_t> sa_hcb_triggers_{0};
    std::atomic<uint64_t> sa_hcb_sam_triggers_{0};
    std::atomic<uint64_t> sa_hcb_simhash_triggers_{0};
    std::atomic<uint64_t> sa_hcb_jl_triggers_{0};
    // Wave-99 Patch 01: Invention AW (SPRT-Latent-Backtrack) telemetry counters.
    std::atomic<uint64_t> sprt_checkpoints_{0};
    std::atomic<uint64_t> sprt_triggers_{0};
    std::atomic<uint64_t> sprt_ak5_rollbacks_{0};
    std::atomic<uint64_t> sprt_progress_vetoes_{0};
    std::atomic<uint64_t> sprt_livelock_caps_{0};
    std::atomic<uint64_t> sprt_junction_bans_{0};
    // Wave-99 Patch 01: UAM-Tree x WSS-MoE A3B2 telemetry counters.
    std::atomic<uint64_t> uam_tree_a3b2_attempts_{0};
    std::atomic<uint64_t> uam_tree_a3b2_used_{0};
    std::atomic<uint64_t> uam_tree_a3b2_branch_a_wins_{0};
    std::atomic<uint64_t> uam_tree_a3b2_branch_b_wins_{0};
    std::atomic<uint64_t> uam_tree_a3b2_accepted_tokens_{0};
    std::atomic<uint64_t> uam_tree_a3b2_gate_rejects_{0};
    std::atomic<uint64_t> specsplice_steps_{0};
    std::atomic<uint64_t> specsplice_drafted_{0};
    std::atomic<uint64_t> specsplice_accepted_{0};
    std::atomic<uint64_t> specsplice_mtp_splices_{0};
    std::atomic<uint64_t> specsplice_anchor_hits_{0};
    std::atomic<uint64_t> specsplice_clamped_{0};

    // W136-D: CONTRACT_13 conformal joint think-stopper counters (default OFF).
    std::atomic<uint64_t> conformal_think_stop_ramps_{0};
    std::atomic<uint64_t> conformal_think_stop_loop_catches_{0};
    std::atomic<uint64_t> conformal_think_stop_convergences_{0};
    // Wave-100 T2: Tri-Stage BP-CTC config & /api/stats counters (default OFF).
    bool                  bp_ctc_enabled_ = false;
    int                   bp_ctc_probe_stride_ = hf::nemochonk::bp_ctc::kDefaultProbeStride;
    std::atomic<uint64_t> bp_ctc_probes_run_{0};
    std::atomic<uint64_t> bp_ctc_early_thinks_triggered_{0};
    std::atomic<uint64_t> bp_ctc_vetoes_contradiction_{0};
    std::atomic<uint64_t> bp_ctc_tokens_saved_est_{0};
    // Wave-102 Patch 01: Invention BP (BP-1S deferred audit + BP-3 Tekken safety LUT, default OFF).
    bool                  bp1s_enabled_ = false;
    bool                  bp1s_real_exec_enabled_ = false;
    int                   bp1s_min_skip_ = hf::nemochonk::bp1s::kMinSkipDefault;
    std::string           bp3_lut_path_;
    std::atomic<uint64_t> bp1s_sync_rounds_{0};
    std::atomic<uint64_t> bp1s_skipped_tokens_{0};
    std::atomic<uint64_t> bp1s_verified_ok_{0};
    std::atomic<uint64_t> bp1s_rollbacks_{0};
    std::atomic<uint64_t> bp1s_bp3_bpe_vetoes_{0};
    std::atomic<uint64_t> bp1s_real_exec_rounds_{0};
    std::atomic<uint64_t> bp1s_real_exec_skipped_tokens_{0};
    std::atomic<uint64_t> bp1s_real_exec_m_sum_{0};
    std::atomic<uint64_t> bp1s_real_exec_rollbacks_{0};
    std::atomic<uint64_t> bp1s_real_exec_clamped_{0};
    // Wave-100 T3: MSWF-XUC water-filling telemetry counters (default OFF).
    std::atomic<uint64_t> mswf_steps_{0};
    std::atomic<uint64_t> mswf_het_steps_{0};
    std::atomic<uint64_t> mswf_total_m_tot_{0};
    std::atomic<uint64_t> mswf_total_draft_k_{0};
    std::atomic<int> mswf_last_m_tot_{0};
    std::array<std::atomic<int>, 4> mswf_last_k_{0, 0, 0, 0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<size_t> cached_vram_free_bytes_{0};
    std::atomic<size_t> cached_vram_total_bytes_{0};

    static deltaseam_service::DeltaSeamServiceConfig make_deltaseam_service_config() noexcept {
        auto cfg = deltaseam_service::DeltaSeamServiceConfig::from_env();
        if (const char* dir = hf::env::get("NEFON_DELTA_SEAM_DIR"); dir && dir[0] != '\0') {
            cfg.allowed_block_dir = dir;
        }
        return cfg;
    }

    PrefixHitTelemetry prefix_telemetry_;
    LiveTelemetry telemetry_;
    ServerLogRingBuffer log_ring_{kDefaultServerLogCapacity};
    LiveSessionMonitor live_monitor_;
    LivingCoreApi living_core_;
    deltaseam_service::DeltaSeamService deltaseam_svc_{make_deltaseam_service_config()};
    const bool infgram_drafter_enabled_{parse_infgram_drafter_env()};
    InfGramServerAdapter infgram_adapter_{infgram_drafter_enabled_};
    GpuTelemetryMonitor gpu_telemetry_;
    // Wave-48B / Wave-82 Track B2 opt-in heterogeneous continuous batching.
    // Declared after other members so constructor initializer order stays warning-free.
    bool b4_studio_turbo_enabled_ = false;
    bool b4_persistent_batch_enabled_ = false;
    bool b4_persistent_bmtp_enabled_ = false;
    bool batch_shared_cow_prefix_enabled_ = false;
    bool batch_hugepage_and_unlock_enabled_ = false;
    bool pro7_async_opticpak_enabled_ = false;
    bool hetero_studio_batch_enabled_ = false;
    bool hetero_runner_enabled_ = false;
    int b4_solo_starvation_threshold_ms_ = 0;
    std::atomic<uint64_t> b4_solo_starvation_yields_{0};
    std::atomic<bool> b4_solo_starvation_active_{false};
    bool hetero_solo_bypass_enabled_ = false;
    SoloBypassCoalescer hetero_solo_bypass_coalescer_;
    std::atomic<size_t> in_flight_generation_requests_{0};
    bool can_bypass_hetero_for_solo();

    int64_t b4_solo_starvation_ms() const noexcept {
        return b4_solo_starvation_threshold_ms_ > 0 ? turn_gate_.oldest_solo_wait_ms() : 0;
    }
    uint64_t b4_solo_starvation_yields() const noexcept {
        return b4_solo_starvation_yields_.load(std::memory_order_relaxed);
    }
    void notify_solo_starvation_changed();
    std::shared_ptr<HeteroBatchRunner> hetero_runner_;
    mutable std::mutex hetero_runner_mtx_;
    std::atomic<void*> svr_ptr_{nullptr};
    opticpak::OpticPakBootWarmupRunner opticpak_warmup_;
    // Wave-98 T3: opt-in idle-gap scheduler (0 threads when OFF) & perf-audit header state.
    idle_gap::IdleGapScheduler idle_gap_scheduler_;
    bool perf_audit_header_enabled_ = false;
    perf_audit::AuditReport perf_audit_report_{};
    std::unique_ptr<pro7_async_vision::Pro7AsyncVisionQueue> pro7_async_vision_;
    // Wave-101 [S2]: opt-in ReasoningRestoreCache + 8-slot rolling pre_gen_pos rewind ring (default OFF).
    bool reasoning_restore_cache_enabled_ = false;
    std::string reasoning_restore_path_;
    ReasoningRestoreCache reasoning_restore_cache_;
    turn_anchor::TurnAnchorRewindRing turn_anchor_ring_;
    // Wave-106 Track 11: sticky auto-cassette router + 450-MemCards BM25 auto-injector (0 B VRAM).
    bool lora_auto_route_enabled_ = false;
    std::string memcard_index_path_;
    int memcard_top_k_ = 3;
    int memcard_max_chars_ = 1800;
    bool memcard_skip_effort_none_ = true;       // Wave-109 Track D: NEFON_MEMCARD_SKIP_EFFORT_NONE
    bool step0_empty_eos_guard_enabled_ = true;  // Wave-109 Track D: NEFON_STEP0_EMPTY_EOS_GUARD
    auto_route::MemCardIndex memcard_index_;
    bool b4_allow_shared_lora_enabled_ = false; // W108-E (P0-3): NEFON_B4_ALLOW_SHARED_LORA
    bool b4_mixed_resident_lora_enabled_ = false; // W110-C: NEFON_B4_MIXED_RESIDENT_LORA (per-step adapter)
};

} // namespace nemochonk
} // namespace hf

#else
} // namespace nemochonk
} // namespace hf
#endif // NEFON_INFGRAM_ADAPTER_ONLY
