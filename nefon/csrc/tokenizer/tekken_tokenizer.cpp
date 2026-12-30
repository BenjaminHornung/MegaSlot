#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "tekken_tokenizer.hpp"
#include "nemochonk_tekken_bincache.hpp"
#include "nemochonk_tekken_parallel.hpp"
#include "env_compat.hpp"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace hf {
namespace nemochonk {

namespace {

// Fallback Tekken pre-tokenization regex when tekken.json omits config.pattern.
static constexpr const char* kDefaultTekkenPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static std::string base64_decode(std::string_view in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

static size_t find_invalid_utf8_span(std::string_view s) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = p[i];
        if (b0 < 0x80) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80) return i;
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= n) return i;
            const unsigned char b1 = p[i + 1], b2 = p[i + 2];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return i;
            if (b0 == 0xE0 && b1 < 0xA0) return i;
            if (b0 == 0xED && b1 >= 0xA0) return i;
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= n) return i;
            const unsigned char b1 = p[i + 1], b2 = p[i + 2], b3 = p[i + 3];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return i;
            if (b0 == 0xF0 && b1 < 0x90) return i;
            if (b0 == 0xF4 && b1 > 0x8F) return i;
            i += 4;
        } else {
            return i;
        }
    }
    return n;
}

} // namespace

struct TekkenTokenizer::ParallelIndex {
    tekken_parallel::FlatByteRankTable table;
};

bool TekkenTokenizer::parallel_encode_enabled() const noexcept {
    const int ovr = parallel_override_.load(std::memory_order_relaxed);
    if (ovr >= 0) return ovr != 0;
    const char* s = hf::env::get("NEFON_TEKKEN_PARALLEL_ENCODE");
    if (!s || s[0] == '\0') return false;
    return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
}

bool TekkenTokenizer::bin_cache_enabled() const noexcept {
    const int ovr = bin_cache_override_.load(std::memory_order_relaxed);
    if (ovr >= 0) return ovr != 0;
    const char* s = hf::env::get("NEFON_TEKKEN_BIN_CACHE");
    if (!s || s[0] == '\0') return false;
    return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
}

std::shared_ptr<const TekkenTokenizer::ParallelIndex> TekkenTokenizer::ensure_parallel_index() const {
    std::lock_guard<std::mutex> lk(parallel_mu_);
    if (!parallel_index_) {
        auto idx = std::make_shared<ParallelIndex>();
        idx->table.build_from_encoder_map(encoder_);
        parallel_index_ = std::move(idx);
    }
    return parallel_index_;
}

TekkenTokenizer::~TekkenTokenizer() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
}

void TekkenTokenizer::reset() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
    regex_jit_ = false;
    regex_pattern_verified_ = false;
    {
        std::lock_guard<std::mutex> lk(parallel_mu_);
        parallel_index_.reset();
    }
    cache_.clear(); // the tokens belong to the old vocabulary
    decoder_.clear();
    is_special_.clear();
    encoder_.clear();
    special_map_.clear();
    specials_.clear();
    for (auto& b : special_by_first_byte_) b.clear();

    vocab_size_                 = 262144;
    default_num_special_tokens_ = 1000;

    bos_id_                   = 1;
    eos_id_                   = 2;
    inst_open_id_             = 3;
    inst_close_id_            = 4;
    available_tools_open_id_  = 5;
    available_tools_close_id_ = 6;
    tool_results_open_id_     = 7;
    tool_results_close_id_    = 8;
    tool_calls_id_            = 9;
    system_prompt_open_id_    = 17;
    system_prompt_close_id_   = 18;
    args_id_                  = 32;
    think_open_id_            = 34;
    think_close_id_           = 35;
    model_settings_open_id_   = 36;
    model_settings_close_id_  = 37;

    reasoning_values_         = {"none", "low", "high", "max"};
    default_reasoning_effort_ = "high";
}

void TekkenTokenizer::compile_regex(const std::string& pattern) {
    const std::string& pat = pattern.empty() ? std::string(kDefaultTekkenPattern) : pattern;
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    regex_ = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat.c_str()),
        pat.size(),
        PCRE2_UTF | PCRE2_UCP,
        &errcode, &erroff, nullptr);
    if (!regex_) {
        PCRE2_UCHAR errbuf[256] = {};
        pcre2_get_error_message(errcode, errbuf, sizeof(errbuf));
        throw std::runtime_error(
            "TekkenTokenizer: PCRE2 compile failed at offset " + std::to_string(erroff) +
            ": " + reinterpret_cast<const char*>(errbuf));
    }
    regex_jit_ = (pcre2_jit_compile(regex_, PCRE2_JIT_COMPLETE) == 0);
    regex_pattern_verified_ = tekken_parallel::is_verified_tekken_pattern(pat);
}

void TekkenTokenizer::rebuild_special_index() {
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.second < b.second;
              });
    for (auto& b : special_by_first_byte_) b.clear();
    for (size_t i = 0; i < specials_.size(); ++i) {
        if (!specials_[i].first.empty()) {
            const unsigned char fb = static_cast<unsigned char>(specials_[i].first[0]);
            special_by_first_byte_[fb].push_back(i);
        }
    }
}

void TekkenTokenizer::load(const std::string& model_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    last_load_used_bin_cache_.store(false, std::memory_order_relaxed);
    last_load_rebuilt_bin_cache_.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(bin_cache_mu_);
        last_bin_cache_path_.clear();
    }

    std::string tk_path = model_dir;
    std::error_code ec;
    if (std::filesystem::is_directory(model_dir, ec)) {
        tk_path = model_dir + "/tekken.json";
    }

    const bool use_cache = bin_cache_enabled();
    tekken_bincache::SourceProvenance prov{};
    bool have_prov = false;
    std::vector<std::string> candidates;

    if (use_cache) {
        std::string explicit_dir;
        {
            std::lock_guard<std::mutex> lk(bin_cache_mu_);
            explicit_dir = bin_cache_dir_;
        }
        if (explicit_dir.empty()) {
            if (const char* env_dir = hf::env::get("NEFON_TEKKEN_BIN_CACHE_DIR");
                env_dir && env_dir[0] != '\0') {
                explicit_dir = env_dir;
            }
        }
        std::string prov_err;
        if (tekken_bincache::compute_source_provenance(tk_path, prov, prov_err)) {
            have_prov = true;
            candidates = tekken_bincache::candidate_cache_paths(tk_path, explicit_dir);
            for (const auto& cand : candidates) {
                std::error_code eec;
                if (!std::filesystem::exists(cand, eec) || eec) continue;
                std::string cache_err;
                std::string loaded_pattern;
                uint32_t loaded_base_count = 0u;
                bool ok = tekken_bincache::load_and_verify_mmap(
                    cand,
                    prov,
                    [&](const tekken_bincache::CacheHeader& h,
                        const std::array<int64_t, tekken_bincache::kNumNamedSpecial>& sp_ids,
                        std::string_view pattern,
                        std::string_view default_effort,
                        const std::vector<std::string_view>& reasoning_vals) {
                        reset();
                        vocab_size_ = h.vocab_size;
                        default_num_special_tokens_ = h.default_num_special_tokens;
                        loaded_base_count = h.base_count;
                        loaded_pattern.assign(pattern.data(), pattern.size());
                        decoder_.resize(static_cast<size_t>(vocab_size_));
                        is_special_.assign(static_cast<size_t>(vocab_size_), false);
                        encoder_.reserve(static_cast<size_t>(vocab_size_) * 2u);
                        specials_.reserve(h.num_special_tokens);

                        bos_id_                   = sp_ids[0];
                        eos_id_                   = sp_ids[1];
                        inst_open_id_             = sp_ids[2];
                        inst_close_id_            = sp_ids[3];
                        available_tools_open_id_  = sp_ids[4];
                        available_tools_close_id_ = sp_ids[5];
                        tool_results_open_id_     = sp_ids[6];
                        tool_results_close_id_    = sp_ids[7];
                        tool_calls_id_            = sp_ids[8];
                        system_prompt_open_id_    = sp_ids[9];
                        system_prompt_close_id_   = sp_ids[10];
                        args_id_                  = sp_ids[11];
                        think_open_id_            = sp_ids[12];
                        think_close_id_           = sp_ids[13];
                        model_settings_open_id_   = sp_ids[14];
                        model_settings_close_id_  = sp_ids[15];

                        reasoning_values_.clear();
                        reasoning_values_.reserve(reasoning_vals.size());
                        for (std::string_view rv : reasoning_vals) {
                            reasoning_values_.emplace_back(rv.data(), rv.size());
                        }
                        default_reasoning_effort_.assign(default_effort.data(), default_effort.size());
                    },
                    [&](int32_t id, std::string_view raw_sv) {
                        if (id >= static_cast<int32_t>(decoder_.size())) {
                            decoder_.resize(static_cast<size_t>(id) + 1u);
                            is_special_.resize(static_cast<size_t>(id) + 1u, false);
                        }
                        std::string raw(raw_sv.data(), raw_sv.size());
                        encoder_.emplace(raw, static_cast<int64_t>(id));
                        decoder_[static_cast<size_t>(id)] = std::move(raw);
                    },
                    [&](int32_t id, std::string_view tok_sv) {
                        if (id >= static_cast<int32_t>(decoder_.size())) {
                            decoder_.resize(static_cast<size_t>(id) + 1u);
                            is_special_.resize(static_cast<size_t>(id) + 1u, false);
                        }
                        std::string tok_str(tok_sv.data(), tok_sv.size());
                        decoder_[static_cast<size_t>(id)] = tok_str;
                        is_special_[static_cast<size_t>(id)] = true;
                        specials_.emplace_back(tok_str, id);
                        special_map_[tok_str] = static_cast<int64_t>(id);
                    },
                    cache_err);
                if (ok) {
                    compile_regex(loaded_pattern);
                    rebuild_special_index();
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    last_load_used_bin_cache_.store(true, std::memory_order_relaxed);
                    last_load_ms_.store(ms, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lk(bin_cache_mu_);
                        last_bin_cache_path_ = cand;
                    }
                    std::fprintf(stderr,
                                 "[TekkenTokenizer] Loaded binary cache %s (%u base + %zu special, vocab=%d, eos=%lld, %.2f ms)\n",
                                 cand.c_str(), loaded_base_count, specials_.size(), vocab_size_,
                                 static_cast<long long>(eos_id_), ms);
                    return;
                }
                std::fprintf(stderr,
                             "[TekkenBinCache] Fallback to JSON (rejected %s: %s)\n",
                             cand.c_str(), cache_err.c_str());
            }
        } else {
            std::fprintf(stderr,
                         "[TekkenBinCache] Fallback to JSON (provenance failed for %s: %s)\n",
                         tk_path.c_str(), prov_err.c_str());
        }
    }

    std::ifstream tf(tk_path);
    if (!tf.is_open()) {
        throw std::runtime_error("TekkenTokenizer: cannot open " + tk_path);
    }
    std::ostringstream ss;
    ss << tf.rdbuf();

    if (use_cache && have_prov && !candidates.empty()) {
        tekken_bincache::CachePayloadData payload;
        load_from_json_string_impl(ss.str(), &payload);
        std::vector<uint8_t> payload_bytes;
        tekken_bincache::CacheHeader header{};
        std::string ser_err;
        if (tekken_bincache::build_serialized_image(prov, payload, payload_bytes, header, ser_err)) {
            for (const auto& cand : candidates) {
                std::string werr;
                if (tekken_bincache::write_cache_atomic(cand, header, payload_bytes, werr)) {
                    last_load_rebuilt_bin_cache_.store(true, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lk(bin_cache_mu_);
                        last_bin_cache_path_ = cand;
                    }
                    std::fprintf(stderr,
                                 "[TekkenBinCache] Wrote atomic cache %s (%zu bytes)\n",
                                 cand.c_str(), sizeof(header) + payload_bytes.size());
                    break;
                }
                std::fprintf(stderr,
                             "[TekkenBinCache] Cannot write %s: %s\n",
                             cand.c_str(), werr.c_str());
            }
        } else {
            std::fprintf(stderr, "[TekkenBinCache] Serialize skipped: %s\n", ser_err.c_str());
        }
    } else {
        load_from_json_string_impl(ss.str(), nullptr);
    }

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    last_load_ms_.store(ms, std::memory_order_relaxed);
}

void TekkenTokenizer::load_from_json_string(const std::string& json_text) {
    const auto t0 = std::chrono::steady_clock::now();
    last_load_used_bin_cache_.store(false, std::memory_order_relaxed);
    last_load_rebuilt_bin_cache_.store(false, std::memory_order_relaxed);
    load_from_json_string_impl(json_text, nullptr);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    last_load_ms_.store(ms, std::memory_order_relaxed);
}

void TekkenTokenizer::load_from_json_string_impl(const std::string& json_text, void* out_cache_payload) {
    auto* cache_out = static_cast<tekken_bincache::CachePayloadData*>(out_cache_payload);
    reset();

    nlohmann::json root = nlohmann::json::parse(json_text);

    std::string pattern;
    int cfg_vocab_size = 0;
    if (root.contains("config") && root["config"].is_object()) {
        const auto& cfg = root["config"];
        if (cfg.contains("pattern") && cfg["pattern"].is_string()) {
            pattern = cfg["pattern"].get<std::string>();
        }
        default_num_special_tokens_ = cfg.value("default_num_special_tokens", default_num_special_tokens_);
        if (cfg.contains("default_vocab_size")) {
            cfg_vocab_size = cfg.value("default_vocab_size", 0);
        } else if (cfg.contains("num_vocab_tokens")) {
            cfg_vocab_size = cfg.value("num_vocab_tokens", 0);
        }
    }

    compile_regex(pattern);

    if (cfg_vocab_size > 0) {
        vocab_size_ = cfg_vocab_size;
    } else {
        vocab_size_ = default_num_special_tokens_;
    }

    decoder_.resize(static_cast<size_t>(vocab_size_));
    is_special_.assign(static_cast<size_t>(vocab_size_), false);
    encoder_.reserve(static_cast<size_t>(vocab_size_) * 2);

    int max_id = cfg_vocab_size > 0 ? (cfg_vocab_size - 1) : 0;
    int base_count = 0;

    if (root.contains("vocab") && root["vocab"].is_array()) {
        const auto& vocab = root["vocab"];
        if (cache_out) cache_out->base_tokens.reserve(vocab.size());
        for (size_t i = 0; i < vocab.size(); ++i) {
            const auto& entry = vocab[i];
            if (!entry.is_object()) continue;
            const int32_t rank = entry.contains("rank")
                ? entry["rank"].get<int32_t>()
                : static_cast<int32_t>(i);
            const int32_t id = rank + default_num_special_tokens_;
            if (id < 0) continue;

            std::string raw;
            if (entry.contains("token_bytes") && entry["token_bytes"].is_string()) {
                raw = base64_decode(entry["token_bytes"].get<std::string>());
            } else if (entry.contains("token_str") && entry["token_str"].is_string()) {
                raw = entry["token_str"].get<std::string>();
            }

            if (id >= static_cast<int32_t>(decoder_.size())) {
                decoder_.resize(static_cast<size_t>(id) + 1);
                is_special_.resize(static_cast<size_t>(id) + 1, false);
            }
            if (cache_out) {
                cache_out->base_tokens.push_back(tekken_bincache::TokenEntry{id, raw});
            }
            // id = rank + default_num_special_tokens_ preserves strict rank order for BPE merges
            encoder_.emplace(raw, static_cast<int64_t>(id));
            decoder_[static_cast<size_t>(id)] = std::move(raw);
            if (id > max_id) max_id = id;
            ++base_count;
        }
    }

    if (root.contains("special_tokens") && root["special_tokens"].is_array()) {
        if (cache_out) cache_out->special_tokens.reserve(root["special_tokens"].size());
        for (const auto& sp : root["special_tokens"]) {
            if (!sp.is_object()) continue;
            if (!sp.contains("rank") || !sp.contains("token_str")) continue;
            const int32_t id = sp["rank"].get<int32_t>();
            const std::string tok_str = sp["token_str"].get<std::string>();
            if (id < 0 || tok_str.empty()) continue;

            if (id >= static_cast<int32_t>(decoder_.size())) {
                decoder_.resize(static_cast<size_t>(id) + 1);
                is_special_.resize(static_cast<size_t>(id) + 1, false);
            }
            if (cache_out) {
                cache_out->special_tokens.push_back(tekken_bincache::TokenEntry{id, tok_str});
            }
            decoder_[static_cast<size_t>(id)] = tok_str;
            is_special_[static_cast<size_t>(id)] = true;
            specials_.emplace_back(tok_str, id);
            special_map_[tok_str] = static_cast<int64_t>(id);

            if (tok_str == "<s>") bos_id_ = id;
            else if (tok_str == "</s>") eos_id_ = id;
            else if (tok_str == "[INST]") inst_open_id_ = id;
            else if (tok_str == "[/INST]") inst_close_id_ = id;
            else if (tok_str == "[AVAILABLE_TOOLS]") available_tools_open_id_ = id;
            else if (tok_str == "[/AVAILABLE_TOOLS]") available_tools_close_id_ = id;
            else if (tok_str == "[TOOL_RESULTS]") tool_results_open_id_ = id;
            else if (tok_str == "[/TOOL_RESULTS]") tool_results_close_id_ = id;
            else if (tok_str == "[TOOL_CALLS]") tool_calls_id_ = id;
            else if (tok_str == "[SYSTEM_PROMPT]") system_prompt_open_id_ = id;
            else if (tok_str == "[/SYSTEM_PROMPT]") system_prompt_close_id_ = id;
            else if (tok_str == "[ARGS]") args_id_ = id;
            else if (tok_str == "[THINK]") think_open_id_ = id;
            else if (tok_str == "[/THINK]") think_close_id_ = id;
            else if (tok_str == "[MODEL_SETTINGS]") model_settings_open_id_ = id;
            else if (tok_str == "[/MODEL_SETTINGS]") model_settings_close_id_ = id;

            if (id > max_id) max_id = id;
        }
    }

    vocab_size_ = std::max<int>({cfg_vocab_size, max_id + 1, static_cast<int>(decoder_.size())});
    if (static_cast<int>(decoder_.size()) < vocab_size_) {
        decoder_.resize(static_cast<size_t>(vocab_size_));
        is_special_.resize(static_cast<size_t>(vocab_size_), false);
    }

    rebuild_special_index();

    if (root.contains("model_settings_builder") && root["model_settings_builder"].is_object()) {
        const auto& msb = root["model_settings_builder"];
        if (msb.contains("reasoning_effort")) {
            const auto& re = msb["reasoning_effort"];
            if (re.is_object()) {
                const nlohmann::json* vals = nullptr;
                if (re.contains("values") && re["values"].is_array()) vals = &re["values"];
                else if (re.contains("allowed_values") && re["allowed_values"].is_array()) vals = &re["allowed_values"];
                else if (re.contains("options") && re["options"].is_array()) vals = &re["options"];
                if (vals) {
                    reasoning_values_.clear();
                    for (const auto& v : *vals) {
                        if (v.is_string()) reasoning_values_.push_back(v.get<std::string>());
                    }
                }
                if (re.contains("default") && re["default"].is_string()) {
                    default_reasoning_effort_ = re["default"].get<std::string>();
                } else if (re.contains("default_value") && re["default_value"].is_string()) {
                    default_reasoning_effort_ = re["default_value"].get<std::string>();
                }
            } else if (re.is_array()) {
                reasoning_values_.clear();
                for (const auto& v : re) {
                    if (v.is_string()) reasoning_values_.push_back(v.get<std::string>());
                }
            }
        }
    }

    if (cache_out) {
        cache_out->vocab_size = static_cast<int32_t>(vocab_size_);
        cache_out->default_num_special_tokens = static_cast<int32_t>(default_num_special_tokens_);
        cache_out->base_count = static_cast<uint32_t>(base_count);
        cache_out->pattern = pattern;
        cache_out->default_reasoning_effort = default_reasoning_effort_;
        cache_out->reasoning_values = reasoning_values_;
        cache_out->special_ids = {
            bos_id_, eos_id_, inst_open_id_, inst_close_id_,
            available_tools_open_id_, available_tools_close_id_,
            tool_results_open_id_, tool_results_close_id_,
            tool_calls_id_, system_prompt_open_id_, system_prompt_close_id_,
            args_id_, think_open_id_, think_close_id_,
            model_settings_open_id_, model_settings_close_id_
        };
    }

    std::fprintf(stderr, "[TekkenTokenizer] Loaded %d base BPE tokens + %zu special tokens (vocab=%d, eos=%lld)\n",
                 base_count, specials_.size(), vocab_size_, static_cast<long long>(eos_id_));
}

void TekkenTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int64_t>& out) const {
    if (piece.empty()) return;

    auto full_it = encoder_.find(piece);
    if (full_it != encoder_.end()) {
        out.push_back(full_it->second);
        return;
    }

    constexpr int64_t INF_RANK = std::numeric_limits<int64_t>::max();
    const size_t n = piece.size();
    std::string key;

    if (n > 128) {
        struct Node {
            size_t start;
            size_t end;
            int32_t prev;
            int32_t next;
            int64_t rank;
            bool alive;
        };
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = {i, i + 1, static_cast<int32_t>(i) - 1,
                        (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1, INF_RANK, true};
        }
        auto pair_rank_idx = [&](int32_t idx) -> int64_t {
            if (idx < 0 || !nodes[idx].alive) return INF_RANK;
            int32_t nx = nodes[idx].next;
            if (nx < 0 || !nodes[nx].alive) return INF_RANK;
            key.assign(piece.data() + nodes[idx].start, nodes[nx].end - nodes[idx].start);
            auto it = encoder_.find(key);
            return (it != encoder_.end()) ? it->second : INF_RANK;
        };
        struct HeapItem {
            int64_t rank;
            int32_t idx;
            bool operator>(const HeapItem& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (idx > o.idx);
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (size_t i = 0; i + 1 < n; ++i) {
            int64_t r = pair_rank_idx(static_cast<int32_t>(i));
            nodes[i].rank = r;
            if (r != INF_RANK) pq.push({r, static_cast<int32_t>(i)});
        }
        while (!pq.empty()) {
            auto [r, idx] = pq.top();
            pq.pop();
            if (!nodes[idx].alive || nodes[idx].rank != r) continue;
            int32_t nx = nodes[idx].next;
            if (nx < 0 || !nodes[nx].alive) continue;

            nodes[idx].end = nodes[nx].end;
            nodes[nx].alive = false;
            int32_t nnx = nodes[nx].next;
            nodes[idx].next = nnx;
            if (nnx >= 0) nodes[nnx].prev = idx;

            int32_t pv = nodes[idx].prev;
            if (pv >= 0 && nodes[pv].alive) {
                int64_t pr = pair_rank_idx(pv);
                nodes[pv].rank = pr;
                if (pr != INF_RANK) pq.push({pr, pv});
            }
            int64_t nr = pair_rank_idx(idx);
            nodes[idx].rank = nr;
            if (nr != INF_RANK) pq.push({nr, idx});
        }
        for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
            key.assign(piece.data() + nodes[cur].start, nodes[cur].end - nodes[cur].start);
            auto it = encoder_.find(key);
            if (it != encoder_.end()) out.push_back(it->second);
        }
        return;
    }

    struct Part { size_t start; int64_t rank; };
    std::vector<Part> parts(n + 1);
    for (size_t i = 0; i <= n; ++i) parts[i] = {i, INF_RANK};

    auto pair_rank = [&](size_t idx) -> int64_t {
        if (idx + 2 >= parts.size()) return INF_RANK;
        key.assign(piece.data() + parts[idx].start, parts[idx + 2].start - parts[idx].start);
        auto it = encoder_.find(key);
        return (it != encoder_.end()) ? it->second : INF_RANK;
    };

    for (size_t i = 0; i + 2 < parts.size(); ++i) {
        parts[i].rank = pair_rank(i);
    }

    while (parts.size() > 2) {
        int64_t best_rank = INF_RANK;
        size_t best_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            if (parts[i].rank < best_rank) {
                best_rank = parts[i].rank;
                best_idx = i;
            }
        }
        if (best_rank == INF_RANK) break;

        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        if (best_idx > 0) parts[best_idx - 1].rank = pair_rank(best_idx - 1);
        parts[best_idx].rank = pair_rank(best_idx);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        key.assign(piece.data() + parts[i].start, parts[i + 1].start - parts[i].start);
        auto it = encoder_.find(key);
        if (it != encoder_.end()) {
            out.push_back(it->second);
        }
    }
}

void TekkenTokenizer::encode_ordinary(std::string_view text, std::vector<int64_t>& out) const {
    if (text.empty()) return;
    if (!regex_) {
        throw std::runtime_error("TekkenTokenizer: encode_ordinary called before load()");
    }
    if (parallel_encode_enabled() &&
        text.size() >= tekken_parallel::kDefaultMinParallelBytes) {
        auto pidx = ensure_parallel_index();
        if (pidx && !pidx->table.empty()) {
            tekken_parallel::encode_ordinary_parallel(
                pidx->table,
                regex_,
                regex_jit_,
                regex_pattern_verified_,
                text,
                out,
                parallel_max_threads_.load(std::memory_order_relaxed),
                tekken_parallel::kDefaultMinParallelBytes);
            return;
        }
    }
    out.reserve(out.size() + text.size() / 3 + 16);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(regex_, nullptr);
    size_t span_pos = 0;

    while (span_pos < text.size()) {
        const std::string_view rem = text.substr(span_pos);
        const size_t valid_len = find_invalid_utf8_span(rem);
        if (valid_len > 0) {
            const std::string_view span = rem.substr(0, valid_len);
            const PCRE2_SPTR subj = reinterpret_cast<PCRE2_SPTR>(span.data());
            const PCRE2_SIZE len = span.size();
            PCRE2_SIZE offset = 0;
            while (offset < len) {
                int rc = regex_jit_
                    ? pcre2_jit_match(regex_, subj, len, offset, PCRE2_NO_UTF_CHECK, md, nullptr)
                    : pcre2_match(regex_, subj, len, offset, PCRE2_NO_UTF_CHECK, md, nullptr);
                if (rc < 0) {
                    bpe_encode_piece(span.substr(offset, 1), out);
                    ++offset;
                    continue;
                }
                PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
                PCRE2_SIZE m0 = ov[0], m1 = ov[1];
                if (m0 > offset) {
                    bpe_encode_piece(span.substr(offset, m0 - offset), out);
                }
                if (m1 > m0) {
                    bpe_encode_piece(span.substr(m0, m1 - m0), out);
                    offset = m1;
                } else {
                    ++offset;
                }
            }
            span_pos += valid_len;
        }
        if (span_pos < text.size()) {
            bpe_encode_piece(text.substr(span_pos, 1), out);
            ++span_pos;
        }
    }
    pcre2_match_data_free(md);
}

int64_t TekkenTokenizer::special_token_id(std::string_view name) const {
    auto it = special_map_.find(name);
    if (it != special_map_.end()) return it->second;
    return -1;
}

std::vector<int64_t> TekkenTokenizer::tokenize_segment(std::string_view text, bool allow_special) const {
    std::vector<int64_t> out;
    if (cache_.find(text, allow_special, out)) return out;
    out = tokenize_segment_uncached(text, allow_special);
    cache_.insert(text, allow_special, out.data(), out.size());
    return out;
}

std::vector<int64_t> TekkenTokenizer::tokenize_segment_uncached(std::string_view text, bool allow_special) const {
    std::vector<int64_t> out;
    if (text.empty()) return out;

    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }

    // Greedy longest-first special token scan across ALL leading bytes ('[', '<', etc.).
    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        const auto& bucket = special_by_first_byte_[static_cast<unsigned char>(text[pos])];
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (size_t idx : bucket) {
            const auto& [sp_str, sp_id] = specials_[idx];
            if (pos + sp_str.size() <= text.size() &&
                text.compare(pos, sp_str.size(), sp_str) == 0) {
                matched_id = sp_id;
                matched_len = sp_str.size();
                break; // bucket is sorted longest-first
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                encode_ordinary(text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(static_cast<int64_t>(matched_id));
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        encode_ordinary(text.substr(seg_start), out);
    }
    return out;
}

std::vector<int64_t> TekkenTokenizer::encode(
    std::string_view text,
    bool add_bos,
    bool add_eos,
    bool allow_special
) const {
    std::vector<int64_t> out;
    if (add_bos && bos_id_ >= 0) {
        out.push_back(bos_id_);
    }
    auto body = tokenize_segment(text, allow_special);
    out.insert(out.end(), body.begin(), body.end());
    if (add_eos && eos_id_ >= 0) {
        out.push_back(eos_id_);
    }
    return out;
}

std::string TekkenTokenizer::decode(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int64_t id : ids) {
        if (id >= 0 && id < static_cast<int64_t>(decoder_.size())) {
            const size_t uid = static_cast<size_t>(id);
            if (skip_special_tokens && is_special_[uid]) continue;
            out += decoder_[uid];
        }
    }
    return out;
}

std::string TekkenTokenizer::decode_one(int64_t id, bool skip_special_tokens) const {
    if (id < 0 || id >= static_cast<int64_t>(decoder_.size())) return {};
    const size_t uid = static_cast<size_t>(id);
    if (skip_special_tokens && is_special_[uid]) return {};
    return decoder_[uid];
}

} // namespace nemochonk
} // namespace hf
