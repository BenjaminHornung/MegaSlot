#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tokenizer.hpp" // hf::TransparentStringHash, hf::TransparentStringEq

#include "segment_token_cache.hpp"

struct pcre2_real_code_8;
typedef struct pcre2_real_code_8 pcre2_code_8;

namespace hf {
namespace nemochonk {

// Pure C++20 Tekken BPE Tokenizer for Mistral-5 / NemoChonk (loads tekken.json).
// Base BPE tokens live at ID = rank + default_num_special_tokens; control/special tokens
// live at special_tokens[j].rank (typically 0..999).
class TekkenTokenizer {
public:
    TekkenTokenizer() = default;
    ~TekkenTokenizer();

    TekkenTokenizer(const TekkenTokenizer&) = delete;
    TekkenTokenizer& operator=(const TekkenTokenizer&) = delete;

    void load(const std::string& model_dir);
    void load_from_json_string(const std::string& json_text);

    std::vector<int64_t> encode(
        std::string_view text,
        bool add_bos = false,
        bool add_eos = false,
        bool allow_special = false) const;

    std::vector<int64_t> tokenize_segment(std::string_view text, bool allow_special = false) const;

    // Native-Linux pack / I: exact cache in front of tokenize_segment(), 0 = off (default).
    void set_segment_cache_bytes(size_t bytes) const { cache_.set_limit(bytes); }
    void set_segment_cache_max_msg_bytes(size_t bytes) const { cache_.set_max_msg_bytes(bytes); }
    SegmentTokenCache::Stats segment_cache_stats() const { return cache_.stats(); }

    // Wave-96 T4: opt-in parallel flat-table chunked BPE encoder (NEFON_TEKKEN_PARALLEL_ENCODE=1).
    void set_parallel_encode(bool enabled) const noexcept {
        parallel_override_.store(enabled ? 1 : 0, std::memory_order_relaxed);
    }
    void set_parallel_max_threads(size_t max_threads) const noexcept {
        parallel_max_threads_.store(max_threads, std::memory_order_relaxed);
    }
    bool parallel_encode_enabled() const noexcept;

    // Wave-98 T3: opt-in mmap-friendly binary .tekken.bin cache (NEFON_TEKKEN_BIN_CACHE=1).
    void set_bin_cache_enabled(bool enabled) const noexcept {
        bin_cache_override_.store(enabled ? 1 : 0, std::memory_order_relaxed);
    }
    void set_bin_cache_dir(std::string dir) const {
        std::lock_guard<std::mutex> lk(bin_cache_mu_);
        bin_cache_dir_ = std::move(dir);
    }
    bool bin_cache_enabled() const noexcept;
    bool last_load_used_bin_cache() const noexcept {
        return last_load_used_bin_cache_.load(std::memory_order_relaxed);
    }
    bool last_load_rebuilt_bin_cache() const noexcept {
        return last_load_rebuilt_bin_cache_.load(std::memory_order_relaxed);
    }
    std::string last_bin_cache_path() const {
        std::lock_guard<std::mutex> lk(bin_cache_mu_);
        return last_bin_cache_path_;
    }
    double last_load_ms() const noexcept {
        return last_load_ms_.load(std::memory_order_relaxed);
    }

    std::string decode(const std::vector<int64_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_one(int64_t id, bool skip_special_tokens = false) const;

    // Look up a special token's ID by its literal string (e.g. "[THINK]").
    // Returns -1 when not found.
    int64_t special_token_id(std::string_view name) const;

    // Only eos_id_ ("</s>") is a stop token; never stop on bos_id_ ("<s>").
    bool is_stop_token(int64_t id) const { return id == eos_id_; }

    bool is_special_token(int64_t id) const {
        return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[static_cast<size_t>(id)];
    }

    int vocab_size() const { return vocab_size_; }

    int64_t bos_token_id() const { return bos_id_; }
    int64_t eos_token_id() const { return eos_id_; }
    int64_t inst_open_id() const { return inst_open_id_; }
    int64_t inst_close_id() const { return inst_close_id_; }
    int64_t available_tools_open_id() const { return available_tools_open_id_; }
    int64_t available_tools_close_id() const { return available_tools_close_id_; }
    int64_t tool_results_open_id() const { return tool_results_open_id_; }
    int64_t tool_results_close_id() const { return tool_results_close_id_; }
    int64_t tool_calls_id() const { return tool_calls_id_; }
    int64_t system_prompt_open_id() const { return system_prompt_open_id_; }
    int64_t system_prompt_close_id() const { return system_prompt_close_id_; }
    int64_t args_id() const { return args_id_; }
    int64_t think_open_id() const { return think_open_id_; }
    int64_t think_close_id() const { return think_close_id_; }
    int64_t model_settings_open_id() const { return model_settings_open_id_; }
    int64_t model_settings_close_id() const { return model_settings_close_id_; }

    const std::vector<std::string>& model_settings_reasoning_values() const {
        return reasoning_values_;
    }
    const std::string& default_reasoning_effort() const {
        return default_reasoning_effort_;
    }

    void bpe_encode_piece(std::string_view piece, std::vector<int64_t>& out) const;
    void encode_ordinary(std::string_view text, std::vector<int64_t>& out) const;

private:
    std::vector<int64_t> tokenize_segment_uncached(std::string_view text, bool allow_special) const;
    mutable SegmentTokenCache cache_;
    struct ParallelIndex;
    std::shared_ptr<const ParallelIndex> ensure_parallel_index() const;
    mutable std::mutex parallel_mu_;
    mutable std::shared_ptr<const ParallelIndex> parallel_index_;
    mutable std::atomic<int> parallel_override_{-1}; // -1 = read NEFON_TEKKEN_PARALLEL_ENCODE env, 0 = off, 1 = on
    mutable std::atomic<size_t> parallel_max_threads_{16};
    mutable std::mutex bin_cache_mu_;
    mutable std::string bin_cache_dir_;
    mutable std::string last_bin_cache_path_;
    mutable std::atomic<int> bin_cache_override_{-1}; // -1 = read NEFON_TEKKEN_BIN_CACHE env, 0 = off, 1 = on
    mutable std::atomic<bool> last_load_used_bin_cache_{false};
    mutable std::atomic<bool> last_load_rebuilt_bin_cache_{false};
    mutable std::atomic<double> last_load_ms_{0.0};
    bool regex_pattern_verified_ = false;
    void load_from_json_string_impl(const std::string& json_text, void* out_cache_payload);
    void reset();
    void compile_regex(const std::string& pattern);
    void rebuild_special_index();

    std::vector<std::string> decoder_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int64_t, TransparentStringHash, TransparentStringEq> encoder_;
    std::unordered_map<std::string, int64_t, TransparentStringHash, TransparentStringEq> special_map_;

    // Sorted longest-first for greedy longest-first matching regardless of leading byte ('[', '<', etc.)
    std::vector<std::pair<std::string, int32_t>> specials_;
    std::array<std::vector<size_t>, 256> special_by_first_byte_{};

    pcre2_code_8* regex_ = nullptr;
    bool regex_jit_ = false;

    int vocab_size_ = 262144;
    int default_num_special_tokens_ = 1000;

    int64_t bos_id_                   = 1;
    int64_t eos_id_                   = 2;
    int64_t inst_open_id_             = 3;
    int64_t inst_close_id_            = 4;
    int64_t available_tools_open_id_  = 5;
    int64_t available_tools_close_id_ = 6;
    int64_t tool_results_open_id_     = 7;
    int64_t tool_results_close_id_    = 8;
    int64_t tool_calls_id_            = 9;
    int64_t system_prompt_open_id_    = 17;
    int64_t system_prompt_close_id_   = 18;
    int64_t args_id_                  = 32;
    int64_t think_open_id_            = 34;
    int64_t think_close_id_           = 35;
    int64_t model_settings_open_id_   = 36;
    int64_t model_settings_close_id_  = 37;

    std::vector<std::string> reasoning_values_ = {"none", "low", "high", "max"};
    std::string default_reasoning_effort_      = "high";
};

} // namespace nemochonk
} // namespace hf
