// CPU unit + parity test for DeepSeek-V4.1-Flash config, tokenizer, and Engram hashing.
#include "dsv41_config.hpp"
#include "dsv41_tokenizer.hpp"
#include "inkling2_config.hpp"

#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
void check(bool cond, const char* what) {
    if (cond) { ++g_pass; std::printf("  [ok]   %s\n", what); }
    else { ++g_fail; std::printf("  [FAIL] %s\n", what); }
}
} // namespace

int main(int argc, char** argv) {
    const std::string model_dir = (argc > 1)
        ? argv[1]
        : "/home/aisever/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
    if (!std::filesystem::exists(model_dir + "/config.json")) {
        std::printf("  [skip] %s not present\n", model_dir.c_str());
        return 0;
    }

    check(hf::detect_model_arch(model_dir) == hf::ModelArch::DeepSeekV41,
          "detect_model_arch identifies DeepSeekV41");

    hf::dsv41::Dsv41Config cfg = hf::dsv41::Dsv41Config::load_from_model_dir(model_dir);
    check(cfg.hidden_size == 5120 && cfg.num_hidden_layers == 40 && cfg.n_routed_experts == 384,
          "config geometry matches DSV4.1-Flash-1214 (5120, 40L, 384 experts)");

    hf::dsv41::Dsv41Tokenizer tok;
    tok.load(model_dir, cfg);
    check(tok.vocab_size() == cfg.vocab_size, "tokenizer vocab_size == 129280");
    check(tok.compressed_vocab_size() == cfg.engram_compressed_vocab_size,
          "C++ Engram compressed_vocab_size == 99092 bit-exact!");

    const std::string sample = "The capital of France is Paris. 123456 + café résumé 中文测试!";
    auto ids = tok.encode(sample, true);
    check(!ids.empty() && ids[0] == cfg.bos_token_id, "encode adds BOS=0");
    check(tok.decode(ids, true) == sample, "encode -> decode round-trips bit-exact");

    if (std::filesystem::exists("/tmp/ref_dsv41_engram.bin")) {
        std::ifstream rf("/tmp/ref_dsv41_engram.bin", std::ios::binary);
        char magic[4]; int32_t hdr[6];
        rf.read(magic, 4);
        rf.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        std::vector<int32_t> ref_tm(hdr[0]);
        std::vector<int64_t> ref_mult(hdr[1] * hdr[2]);
        std::vector<int64_t> ref_pr(hdr[1] * 24);
        std::vector<int64_t> ref_off(hdr[1] * 24);
        rf.read(reinterpret_cast<char*>(ref_tm.data()), ref_tm.size() * 4);
        rf.read(reinterpret_cast<char*>(ref_mult.data()), ref_mult.size() * 8);
        rf.read(reinterpret_cast<char*>(ref_pr.data()), ref_pr.size() * 8);
        rf.read(reinterpret_cast<char*>(ref_off.data()), ref_off.size() * 8);

        check(tok.compressed_token_map() == ref_tm, "compressed_token_map[129280] bit-exact vs Python HF tokenizers");
        check(tok.engram_layout().multipliers == ref_mult, "PCG64 Engram multipliers bit-exact vs numpy");
        check(tok.engram_layout().flat_primes == ref_pr, "Engram primes bit-exact");
        check(tok.engram_layout().offsets == ref_off, "Engram offsets bit-exact");
    }

    std::vector<int64_t> erows(ids.size() * tok.engram_layout().layer_ids.size() * tok.engram_layout().cols);
    tok.compute_engram_rows(ids.data(), static_cast<int>(ids.size()), 0, static_cast<int>(ids.size()), erows.data());
    bool bounds_ok = true;
    for (size_t i = 0; i < ids.size(); ++i) {
        for (int l = 0; l < 2; ++l) {
            for (int c = 0; c < 24; ++c) {
                int64_t r = erows[(i * 2 + l) * 24 + c];
                if (r < 0 || r >= cfg.engram_num_embeddings[l]) bounds_ok = false;
            }
        }
    }
    check(bounds_ok, "all computed Engram row IDs within [0, num_embeddings)");

    if (std::filesystem::exists("/tmp/ref_dsv41_tok_check.bin")) {
        std::ifstream tf("/tmp/ref_dsv41_tok_check.bin", std::ios::binary);
        int32_t n_ref = 0;
        tf.read(reinterpret_cast<char*>(&n_ref), 4);
        std::vector<int32_t> ref_ids(n_ref);
        tf.read(reinterpret_cast<char*>(ref_ids.data()), n_ref * 4);
        std::vector<int64_t> ref_rows(static_cast<size_t>(n_ref) * 2 * 24);
        tf.read(reinterpret_cast<char*>(ref_rows.data()), ref_rows.size() * 8);
        check(ids == ref_ids, "encode(sample) IDs bit-exact vs Python HF tokenizers");
        check(erows == ref_rows, "compute_engram_rows() bit-exact vs engram_hash.py Hasher");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
