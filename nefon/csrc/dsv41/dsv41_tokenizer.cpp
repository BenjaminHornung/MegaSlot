#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "dsv41_tokenizer.hpp"
#include "dsv41_unicode_fold.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {
namespace dsv41 {
namespace {

uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

void build_byte_level_tables(std::string byte_to_utf8[256], std::unordered_map<std::string, uint8_t>& utf8_to_byte) {
    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        int cp = direct[b] ? b : next_cp++;
        byte_to_utf8[b] = cp_to_utf8(cp);
        utf8_to_byte[byte_to_utf8[b]] = static_cast<uint8_t>(b);
    }
}

std::string decode_byte_level_piece(const std::string& raw, const std::unordered_map<std::string, uint8_t>& utf8_to_byte) {
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        uint8_t c = static_cast<uint8_t>(raw[i]);
        size_t clen = 1;
        if ((c & 0xE0) == 0xC0) clen = 2;
        else if ((c & 0xF0) == 0xE0) clen = 3;
        else if ((c & 0xF8) == 0xF0) clen = 4;
        if (i + clen > raw.size()) clen = 1;
        std::string ch = raw.substr(i, clen);
        auto it = utf8_to_byte.find(ch);
        if (it != utf8_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(ch);
        }
        i += clen;
    }
    return out;
}

bool has_utf8_replacement_char(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            ++i;
        } else if ((b0 & 0xE0) == 0xC0) {
            if (i + 1 >= n) return true;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0) != 0x80 || b0 < 0xC2) return true;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            if (i + 2 >= n) return true;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return true;
            uint32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF) || cp == 0xFFFD) return true;
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0) {
            if (i + 3 >= n) return true;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return true;
            uint32_t cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) return true;
            i += 4;
        } else {
            return true;
        }
    }
    return false;
}

std::string normalize_for_engram(const std::string& s) {
    std::string folded;
    folded.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            char c = static_cast<char>(b0);
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            folded.push_back(c);
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t clen = 1;
        if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F);
            clen = 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((b0 & 0x0F) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3F);
            clen = 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((b0 & 0x07) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3F);
            clen = 4;
        }
        const UnicodeFoldEntry* lo = kDsv41UnicodeFold;
        const UnicodeFoldEntry* hi = kDsv41UnicodeFold + kDsv41UnicodeFoldCount;
        const UnicodeFoldEntry* it = std::lower_bound(lo, hi, cp, [](const UnicodeFoldEntry& e, uint32_t key) {
            return e.cp < key;
        });
        if (it != hi && it->cp == cp) {
            folded.append(it->folded);
        } else {
            folded.append(s, i, clen);
        }
        i += clen;
    }

    std::string collapsed;
    collapsed.reserve(folded.size());
    bool prev_ws = false;
    for (char c : folded) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!prev_ws) {
                collapsed.push_back(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push_back(c);
            prev_ws = false;
        }
    }
    if (collapsed == " ") return " ";
    size_t st = 0;
    while (st < collapsed.size() && std::isspace(static_cast<unsigned char>(collapsed[st]))) ++st;
    size_t en = collapsed.size();
    while (en > st && std::isspace(static_cast<unsigned char>(collapsed[en - 1]))) --en;
    return collapsed.substr(st, en - st);
}

void split_isolated_pcre2(pcre2_code* re, const std::string& in, std::vector<std::string>& out) {
    if (!re || in.empty()) {
        if (!in.empty()) out.push_back(in);
        return;
    }
    pcre2_match_data* mdata = pcre2_match_data_create_from_pattern(re, nullptr);
    PCRE2_SIZE pos = 0;
    const PCRE2_SIZE len = in.size();
    while (pos < len) {
        int rc = pcre2_jit_match(re, reinterpret_cast<PCRE2_SPTR>(in.data()), len, pos, 0, mdata, nullptr);
        if (rc == PCRE2_ERROR_JIT_BADOPTION || rc == PCRE2_ERROR_BADMAGIC) {
            rc = pcre2_match(re, reinterpret_cast<PCRE2_SPTR>(in.data()), len, pos, 0, mdata, nullptr);
        }
        if (rc < 0) {
            out.push_back(in.substr(pos));
            break;
        }
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(mdata);
        if (ov[0] > pos) {
            out.push_back(in.substr(pos, ov[0] - pos));
        }
        if (ov[1] > ov[0]) {
            out.push_back(in.substr(ov[0], ov[1] - ov[0]));
            pos = ov[1];
        } else {
            out.push_back(in.substr(pos, 1));
            ++pos;
        }
    }
    pcre2_match_data_free(mdata);
}

} // namespace

Dsv41Tokenizer::~Dsv41Tokenizer() {
    for (auto* re : split_regexes_) {
        if (re) pcre2_code_free(re);
    }
    split_regexes_.clear();
}

void Dsv41Tokenizer::load(const std::string& model_dir, const Dsv41Config& cfg) {
    for (auto* re : split_regexes_) {
        if (re) pcre2_code_free(re);
    }
    split_regexes_.clear();

    bos_id_ = cfg.bos_token_id;
    eos_id_ = cfg.eos_token_id;
    pad_id_ = cfg.pad_token_id;
    engram_lay_ = Dsv41EngramLayout::build(cfg);

    const std::string tj_path = model_dir + "/tokenizer.json";
    std::ifstream f(tj_path);
    if (!f.is_open()) {
        throw std::runtime_error("Dsv41Tokenizer: failed to open " + tj_path);
    }
    nlohmann::json root;
    f >> root;

    if (root.contains("pre_tokenizer") && root["pre_tokenizer"].is_object()) {
        const auto& pt = root["pre_tokenizer"];
        auto compile_split = [&](const nlohmann::json& sub) {
            if (sub.value("type", "") == "Split" && sub.contains("pattern") &&
                sub["pattern"].is_object() && sub["pattern"].contains("Regex")) {
                const std::string pat = sub["pattern"]["Regex"].get<std::string>();
                int errcode = 0;
                PCRE2_SIZE erroff = 0;
                pcre2_code* re = pcre2_compile(
                    reinterpret_cast<PCRE2_SPTR>(pat.data()), pat.size(),
                    PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
                if (!re) {
                    throw std::runtime_error("Dsv41Tokenizer: PCRE2 compile failed for pattern: " + pat);
                }
                pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
                split_regexes_.push_back(re);
            }
        };
        if (pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
            for (const auto& sub : pt["pretokenizers"]) compile_split(sub);
        } else {
            compile_split(pt);
        }
    }

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    build_byte_level_tables(byte_to_utf8, utf8_to_byte);

    int32_t max_id = 0;
    if (root.contains("model") && root["model"].contains("vocab")) {
        for (auto it = root["model"]["vocab"].begin(); it != root["model"]["vocab"].end(); ++it) {
            max_id = std::max(max_id, it.value().get<int32_t>());
        }
    }
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            max_id = std::max(max_id, at.value("id", 0));
        }
    }

    id_to_piece_.assign(static_cast<size_t>(max_id + 1), "");
    id_to_raw_token_.assign(static_cast<size_t>(max_id + 1), "");
    is_special_.assign(static_cast<size_t>(max_id + 1), 0u);
    piece_to_id_.clear();
    merge_ranks_.clear();
    specials_.clear();

    if (root.contains("model") && root["model"].contains("vocab")) {
        for (auto it = root["model"]["vocab"].begin(); it != root["model"]["vocab"].end(); ++it) {
            const std::string& raw = it.key();
            int32_t id = it.value().get<int32_t>();
            if (id >= 0 && id <= max_id) {
                id_to_raw_token_[id] = raw;
                id_to_piece_[id] = decode_byte_level_piece(raw, utf8_to_byte);
                piece_to_id_[id_to_piece_[id]] = id;
            }
        }
    }

    if (root.contains("model") && root["model"].contains("merges") && root["model"]["merges"].is_array()) {
        int32_t rank = 0;
        for (const auto& m : root["model"]["merges"]) {
            std::string a, b;
            if (m.is_string()) {
                const std::string s = m.get<std::string>();
                size_t sp = s.find(' ');
                if (sp == std::string::npos) { ++rank; continue; }
                a = s.substr(0, sp);
                b = s.substr(sp + 1);
            } else if (m.is_array() && m.size() == 2) {
                a = m[0].get<std::string>();
                b = m[1].get<std::string>();
            } else {
                ++rank;
                continue;
            }
            a = decode_byte_level_piece(a, utf8_to_byte);
            b = decode_byte_level_piece(b, utf8_to_byte);
            auto ita = piece_to_id_.find(a);
            auto itb = piece_to_id_.find(b);
            if (ita != piece_to_id_.end() && itb != piece_to_id_.end()) {
                merge_ranks_[pack_pair(ita->second, itb->second)] = rank;
            }
            ++rank;
        }
    }

    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            const std::string content = at.value("content", "");
            int32_t id = at.value("id", -1);
            if (!content.empty() && id >= 0 && id <= max_id) {
                id_to_raw_token_[id] = content;
                id_to_piece_[id] = content;
                piece_to_id_[content] = id;
                is_special_[id] = at.value("special", true) ? 1u : 0u;
                specials_.push_back({content, id});
            }
        }
        std::sort(specials_.begin(), specials_.end(), [](const SpecialEntry& a, const SpecialEntry& b) {
            return a.text.size() > b.text.size();
        });
    }

    build_compressed_token_map(cfg.engram_pad_token_id);
}

void Dsv41Tokenizer::build_compressed_token_map(int32_t engram_pad_token_id) {
    const int N = static_cast<int>(id_to_piece_.size());
    compressed_map_.assign(static_cast<size_t>(N), 0);
    std::unordered_map<std::string, int32_t> key_to_new;
    key_to_new.reserve(static_cast<size_t>(N));

    for (int tid = 0; tid < N; ++tid) {
        const std::string& decoded = id_to_piece_[tid];
        std::string key;
        if (has_utf8_replacement_char(decoded)) {
            key = id_to_raw_token_[tid];
        } else {
            std::string normalized = normalize_for_engram(decoded);
            key = normalized.empty() ? decoded : normalized;
        }
        auto it = key_to_new.find(key);
        int32_t nid = 0;
        if (it == key_to_new.end()) {
            nid = static_cast<int32_t>(key_to_new.size());
            key_to_new.emplace(std::move(key), nid);
        } else {
            nid = it->second;
        }
        compressed_map_[tid] = nid;
    }
    compressed_vocab_size_ = static_cast<int>(key_to_new.size());
    engram_pad_mapped_ = (engram_pad_token_id >= 0 && engram_pad_token_id < N)
        ? compressed_map_[engram_pad_token_id]
        : 0;
}

void Dsv41Tokenizer::bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    auto full_it = piece_to_id_.find(piece);
    if (full_it != piece_to_id_.end() && !is_special_[full_it->second]) {
        out.push_back(full_it->second);
        return;
    }
    std::vector<int32_t> syms;
    syms.reserve(piece.size());
    for (unsigned char c : piece) {
        std::string s(1, static_cast<char>(c));
        auto it = piece_to_id_.find(s);
        if (it != piece_to_id_.end()) {
            syms.push_back(it->second);
        }
    }
    if (syms.size() <= 1) {
        out.insert(out.end(), syms.begin(), syms.end());
        return;
    }
    while (syms.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_pos = syms.size();
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_ranks_.find(pack_pair(syms[i], syms[i + 1]));
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_pos == syms.size()) break;
        const std::string merged = id_to_piece_[syms[best_pos]] + id_to_piece_[syms[best_pos + 1]];
        auto mit = piece_to_id_.find(merged);
        if (mit == piece_to_id_.end()) break;
        syms[best_pos] = mit->second;
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
    }
    out.insert(out.end(), syms.begin(), syms.end());
}

void Dsv41Tokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    std::vector<std::string> cur{text}, next;
    for (pcre2_code* re : split_regexes_) {
        next.clear();
        for (const auto& chunk : cur) {
            split_isolated_pcre2(re, chunk, next);
        }
        cur.swap(next);
    }
    for (const auto& piece : cur) {
        bpe_encode_piece(piece, out);
    }
}

std::vector<int32_t> Dsv41Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 4);
    if (add_bos) out.push_back(bos_id_);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        const SpecialEntry* best_sp = nullptr;
        for (const auto& sp : specials_) {
            size_t found = text.find(sp.text, pos);
            if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
                best_pos = found;
                best_sp = &sp;
            }
        }
        if (!best_sp) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_sp->id);
        pos = best_pos + best_sp->text.size();
    }
    return out;
}

std::string Dsv41Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) return "";
    return id_to_piece_[id];
}

std::string Dsv41Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) continue;
        if (skip_special_tokens && is_special_[id]) continue;
        out.append(id_to_piece_[id]);
    }
    return out;
}

std::string Dsv41Tokenizer::format_chat(
    const std::vector<Dsv41ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking,
    const std::string& tools_json_lines,
    int reasoning_effort_pct
) const {
    std::string out = "<｜begin▁of▁sentence｜>";
    std::string sys_msg;
    size_t start_idx = 0;
    if (!messages.empty() && messages[0].role == "system") {
        sys_msg = messages[0].content;
        start_idx = 1;
    }
    if (!sys_msg.empty() || !tools_json_lines.empty()) {
        out += sys_msg;
        if (!tools_json_lines.empty()) {
            if (!sys_msg.empty()) out += "\n\n";
            out += "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
                   "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
                   "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
                   "### Available Tool Schemas\n\n" + tools_json_lines + "\n";
        }
    }
    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            out += "<｜User｜>" + m.content;
        } else if (m.role == "assistant") {
            out += "<｜Assistant｜></think>" + m.content + "<｜end▁of▁sentence｜>";
        } else if (m.role == "tool") {
            out += "<｜User｜><tool_result>\n" + m.content + "\n</tool_result>";
        }
    }
    if (add_generation_prompt) {
        out += "<｜Assistant｜>";
        if (enable_thinking) {
            (void)reasoning_effort_pct;
            out += "<think>\n";
        } else {
            out += "</think>";
        }
    }
    return out;
}

void Dsv41Tokenizer::compute_engram_rows(
    const int32_t* all_tokens,
    int total_len,
    int eval_start,
    int eval_count,
    int64_t* out_rows
) const {
    const int L = static_cast<int>(engram_lay_.layer_ids.size());
    const int mx = engram_lay_.max_ngram;
    const int nh = engram_lay_.n_heads;
    const int cols = engram_lay_.cols;
    const int cm_sz = static_cast<int>(compressed_map_.size());

    auto map_tok = [&](int pos) -> int64_t {
        if (pos < 0 || pos >= total_len) return engram_pad_mapped_;
        int32_t tid = all_tokens[pos];
        if (tid < 0 || tid >= cm_sz) return engram_pad_mapped_;
        return compressed_map_[tid];
    };

    for (int t = 0; t < eval_count; ++t) {
        const int pos = eval_start + t;
        for (int li = 0; li < L; ++li) {
            const int64_t* mptr = engram_lay_.multipliers.data() + static_cast<size_t>(li) * mx;
            const int64_t* pptr = engram_lay_.flat_primes.data() + static_cast<size_t>(li) * cols;
            const int64_t* optr = engram_lay_.offsets.data() + static_cast<size_t>(li) * cols;

            int64_t c0 = map_tok(pos);
            uint64_t rolling = static_cast<uint64_t>(c0 * mptr[0]);
            int64_t* dst = out_rows + (static_cast<size_t>(t) * L + li) * cols;

            for (int ng = 1; ng < mx; ++ng) {
                int64_t cs = map_tok(pos - ng);
                rolling ^= static_cast<uint64_t>(cs * mptr[ng]);
                const int64_t r_signed = static_cast<int64_t>(rolling);
                for (int h = 0; h < nh; ++h) {
                    const int col = (ng - 1) * nh + h;
                    const int64_t pr = pptr[col];
                    int64_t rem = r_signed % pr;
                    if (rem < 0) rem += pr;
                    dst[col] = rem + optr[col];
                }
            }
        }
    }
}

} // namespace dsv41
} // namespace hf
