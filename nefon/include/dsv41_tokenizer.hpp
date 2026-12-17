#pragma once
// Pure C++20 ByteLevel BPE tokenizer, Engram n-gram hasher, and DeepSeek-V4.1 chat formatter.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dsv41_config.hpp"

struct pcre2_real_code_8;

namespace hf {
namespace dsv41 {

struct Dsv41ChatMessage {
    std::string role;    // system | user | assistant | tool
    std::string content;
};

class Dsv41Tokenizer {
public:
    Dsv41Tokenizer() = default;
    ~Dsv41Tokenizer();
    Dsv41Tokenizer(const Dsv41Tokenizer&) = delete;
    Dsv41Tokenizer& operator=(const Dsv41Tokenizer&) = delete;

    void load(const std::string& model_dir, const Dsv41Config& cfg);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_token(int32_t id) const;

    std::string format_chat(
        const std::vector<Dsv41ChatMessage>& messages,
        bool add_generation_prompt = true,
        bool enable_thinking = true,
        const std::string& tools_json_lines = "",
        int reasoning_effort_pct = 75
    ) const;

    void compute_engram_rows(
        const int32_t* all_tokens,
        int total_len,
        int eval_start,
        int eval_count,
        int64_t* out_rows
    ) const;

    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }
    int compressed_vocab_size() const { return compressed_vocab_size_; }
    const std::vector<int32_t>& compressed_token_map() const { return compressed_map_; }
    const Dsv41EngramLayout& engram_layout() const { return engram_lay_; }
    int32_t bos_token_id() const { return bos_id_; }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }

private:
    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_raw_token_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, int32_t> merge_ranks_;
    struct SpecialEntry {
        std::string text;
        int32_t id;
    };
    std::vector<SpecialEntry> specials_;
    std::vector<pcre2_real_code_8*> split_regexes_;

    Dsv41EngramLayout engram_lay_;
    std::vector<int32_t> compressed_map_;
    int compressed_vocab_size_ = 0;
    int32_t engram_pad_mapped_ = 0;
    int32_t bos_id_ = 0;
    int32_t eos_id_ = 1;
    int32_t pad_id_ = 2;

    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;
    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const;
    void build_compressed_token_map(int32_t engram_pad_token_id);
};

} // namespace dsv41
} // namespace hf
