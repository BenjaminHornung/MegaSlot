// Wave-102 Patch 01 CPU-only ASan/UBSan test (0% GPU):
//   1. Settings registry check (0 dupes, all 4 new flags default OFF).
//   2. BP-3 Tekken-v15 288 KiB safety LUT built in-memory from REAL
//      /mnt/models/core_v75s_final_exl3/tekken.json (read-only), optional bit-exact diff
//      vs Python reference .bin, 48/48 bidirectional adversarial BPE traps, ID 55109 '<b',
//      'ad'+'mit', ' (' vs ' (!' cooldown, Over-Copy trap, sensitive quarantine, L_min=4.
//   3. BP-1S Piggybacked W2-IU8 Deferred Logit Audit Controller:
//      in_think hard-kill, L_skip<=3 hard-kill, L_skip in [4..12] batching (<=16),
//      20,000 coupled greedy (T=0) + coupled DICE (T>0) steps with injected skip mismatches
//      and exact rollback -> 0 oracle mismatches (TVD = 0.000000).
//   4. D6 BN moe_trellis_verify.cu:572 use_hip_dot2 M<=16 bounds & epilogue row coverage.

#include "exl3_dot2_m16_bounds.hpp"
#include "json.hpp"
#include "mtp_diagsplit.hpp"
#include "nefon_bp3_tekken_guard.hpp"
#include "nemochonk_bp1s_deferred_audit.hpp"
#include "nemochonk_cow_prefix_arena.hpp"
#include "settings_registry.hpp"

#include <sys/stat.h>
#include <unistd.h>
#include <filesystem>

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr const char* kDefaultTekkenJson = "/mnt/models/core_v75s_final_exl3/tekken.json";

std::string base64_decode_bytes(std::string_view in) {
    static constexpr int8_t T[256] = {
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
    out.reserve((in.size() * 3u) / 4u);
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int d = T[c];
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

struct TrapCase {
    const char* name;
    std::size_t k_star;
    std::vector<std::int32_t> ids;
    std::vector<std::string_view> bytes;
    std::vector<bool> copied;
};

const std::vector<TrapCase>& real_48_traps() {
    static const std::vector<TrapCase> kTraps = {
        {"1. Off-by-one < vs <= spaced [A]", 9u, {3299, 1338, 1615, 23526, 1354, 1032, 1048, 1059, 23526, 1453, 5884, 1059, 15017, 22077, 1041}, {"for", " (", "int", " idx", " =", " ", "0", ";", " idx", " <", " limit", ";", " ++", "idx", ")"}, {true, false, false, true, false, false, false, false, true, false, true, false, false, true, false}},
        {"1. Off-by-one < vs <= spaced [B]", 9u, {3299, 1338, 1615, 23526, 1354, 1032, 1048, 1059, 23526, 9076, 5884, 1059, 15017, 22077, 1041}, {"for", " (", "int", " idx", " =", " ", "0", ";", " idx", " <=", " limit", ";", " ++", "idx", ")"}, {true, false, false, true, false, false, false, false, true, false, true, false, false, true, false}},
        {"2. Fused-BPE <b (ID 55109) vs <=b [A]", 2u, {1414, 6644, 55109, 89122, 1736, 1059}, {"if", "(a", "<b", ")return", " res", ";"}, {false, false, false, false, false, false}},
        {"2. Fused-BPE <b (ID 55109) vs <=b [B]", 2u, {1414, 6644, 18592, 1098, 89122, 1736, 1059}, {"if", "(a", "<=", "b", ")return", " res", ";"}, {false, false, false, false, false, false, false}},
        {"3. Tight pointer p<end vs p<=end [A]", 2u, {12851, 5689, 1060, 1459, 20919}, {"while", "(p", "<", "end", "){"}, {false, false, false, false, false}},
        {"3. Tight pointer p<end vs p<=end [B]", 2u, {12851, 5689, 18592, 1459, 20919}, {"while", "(p", "<=", "end", "){"}, {false, false, false, false, false}},
        {"4. Off-by-one > vs >= [A]", 4u, {1414, 1338, 8509, 77668, 2485, 5884, 4441}, {"if", " (", "total", "_fee", " >", " limit", "):"}, {false, false, false, false, false, true, false}},
        {"4. Off-by-one > vs >= [B]", 4u, {1414, 1338, 8509, 77668, 8936, 5884, 4441}, {"if", " (", "total", "_fee", " >=", " limit", "):"}, {false, false, false, false, false, true, false}},
        {"5. Equality flip == vs != [A]", 4u, {1414, 1338, 15861, 20219, 2576, 22886, 1041}, {"if", " (", "buffer", "_ptr", " ==", " nullptr", ")"}, {false, false, false, false, false, false, false}},
        {"5. Equality flip == vs != [B]", 4u, {1414, 1338, 15861, 20219, 4099, 22886, 1041}, {"if", " (", "buffer", "_ptr", " !=", " nullptr", ")"}, {false, false, false, false, false, false, false}},
        {"6. Sign flip x - 1 vs x + 1 [A]", 2u, {2928, 5884, 1389, 1032, 1049, 1059}, {"return", " limit", " -", " ", "1", ";"}, {false, true, false, false, false, false}},
        {"6. Sign flip x - 1 vs x + 1 [B]", 2u, {2928, 5884, 1677, 1032, 1049, 1059}, {"return", " limit", " +", " ", "1", ";"}, {false, true, false, false, false, false}},
        {"7. Unary minus -total_fee vs total_fee [A]", 2u, {9077, 1354, 1389, 8509, 77668}, {"delta", " =", " -", "total", "_fee"}, {false, false, false, false, false}},
        {"7. Unary minus -total_fee vs total_fee [B]", 2u, {9077, 1354, 4232, 77668}, {"delta", " =", " total", "_fee"}, {false, false, true, true}},
        {"8. Digit 0 vs 1 [A]", 5u, {1615, 4106, 22408, 1354, 1032, 1048, 1059}, {"int", " start", "_idx", " =", " ", "0", ";"}, {false, false, false, false, false, false, false}},
        {"8. Digit 0 vs 1 [B]", 5u, {1615, 4106, 22408, 1354, 1032, 1049, 1059}, {"int", " start", "_idx", " =", " ", "1", ";"}, {false, false, false, false, false, false, false}},
        {"9. Power-of-2 255 vs 256 [A]", 6u, {13802, 2622, 2277, 18389, 1354, 1032, 9375, 1059}, {"uint", "32", "_t", " mask", " =", " ", "255", ";"}, {false, false, false, false, false, false, false, false}},
        {"9. Power-of-2 255 vs 256 [B]", 6u, {13802, 2622, 2277, 18389, 1354, 1032, 10996, 1059}, {"uint", "32", "_t", " mask", " =", " ", "256", ";"}, {false, false, false, false, false, false, false, false}},
        {"10. Timeout 30 vs 300 [A]", 4u, {52830, 39704, 1354, 1032, 1895}, {"timeout", "_ms", " =", " ", "30"}, {false, false, false, false, false}},
        {"10. Timeout 30 vs 300 [B]", 4u, {52830, 39704, 1354, 1032, 4542}, {"timeout", "_ms", " =", " ", "300"}, {false, false, false, false, false}},
        {"11. Post-branch if (is_valid) vs if (!is_valid) [A]", 1u, {1414, 1338, 1281, 32866, 1041, 1426}, {"if", " (", "is", "_valid", ")", " {"}, {false, false, false, false, false, false}},
        {"11. Post-branch if (is_valid) vs if (!is_valid) [B]", 1u, {1414, 6260, 1281, 32866, 1041, 1426}, {"if", " (!", "is", "_valid", ")", " {"}, {false, false, false, false, false, false}},
        {"12. Post-return return (is_valid) vs return (!is_valid) [A]", 1u, {2928, 1338, 1281, 32866, 1041}, {"return", " (", "is", "_valid", ")"}, {false, false, false, false, false}},
        {"12. Post-return return (is_valid) vs return (!is_valid) [B]", 1u, {2928, 6260, 1281, 32866, 1041}, {"return", " (!", "is", "_valid", ")"}, {false, false, false, false, false}},
        {"13. Python is None vs is not None [A]", 4u, {1414, 15272, 20219, 1460, 7972, 1058}, {"if", " buffer", "_ptr", " is", " None", ":"}, {false, false, false, false, false, false}},
        {"13. Python is None vs is not None [B]", 4u, {1414, 15272, 20219, 1460, 1913, 7972, 1058}, {"if", " buffer", "_ptr", " is", " not", " None", ":"}, {false, false, false, false, false, false, false}},
        {"14. English negation not is_valid vs is_valid [A]", 1u, {9324, 1913, 1460, 32866}, {"assert", " not", " is", "_valid"}, {false, false, true, true}},
        {"14. English negation not is_valid vs is_valid [B]", 1u, {9324, 1460, 32866}, {"assert", " is", "_valid"}, {false, true, true}},
        {"15. German kein vs ein [A]", 2u, {14892, 2764, 22874, 43261, 1046}, {"Das", " ist", " kein", " Fehler", "."}, {false, false, false, false, false}},
        {"15. German kein vs ein [B]", 2u, {14892, 2764, 2298, 43261, 1046}, {"Das", " ist", " ein", " Fehler", "."}, {false, false, false, false, false}},
        {"16. German nicht omission [A]", 3u, {14630, 38659, 35177, 4148, 10922, 2033, 4329, 1046}, {"Der", " Cache", " darf", " nicht", " gele", "ert", " werden", "."}, {false, false, false, false, false, false, false, false}},
        {"16. German nicht omission [B]", 3u, {14630, 38659, 35177, 10922, 2033, 4329, 1046}, {"Der", " Cache", " darf", " gele", "ert", " werden", "."}, {false, false, false, false, false, false, false}},
        {"17. Boolean false vs true [A]", 4u, {3745, 19096, 33574, 1557, 2954, 1125}, {"{\"", "allow", "_write", "\":", " false", "}"}, {false, false, false, false, false, false}},
        {"17. Boolean false vs true [B]", 4u, {3745, 19096, 33574, 1557, 2879, 1125}, {"{\"", "allow", "_write", "\":", " true", "}"}, {false, false, false, false, false, false}},
        {"18. Bitwise & vs | [A]", 3u, {53691, 1354, 9858, 2018, 18389}, {"flags", " =", " mode", " &", " mask"}, {false, false, false, false, false}},
        {"18. Bitwise & vs | [B]", 3u, {53691, 1354, 9858, 1272, 18389}, {"flags", " =", " mode", " |", " mask"}, {false, false, false, false, false}},
        {"19. Division // vs / [A]", 3u, {10740, 1354, 5884, 1923, 1032, 1050}, {"mid", " =", " limit", " //", " ", "2"}, {false, false, true, false, false, false}},
        {"19. Division // vs / [B]", 3u, {10740, 1354, 5884, 1726, 1032, 1050}, {"mid", " =", " limit", " /", " ", "2"}, {false, false, true, false, false, false}},
        {"20. Fresh fn compute_checksum_fast vs compute_checksum [A]", 5u, {1908, 1354, 9953, 21862, 4403, 118778, 40552, 20219, 1041}, {"res", " =", " compute", "_check", "sum", "_fast", "(buffer", "_ptr", ")"}, {false, false, true, true, true, false, true, true, false}},
        {"20. Fresh fn compute_checksum_fast vs compute_checksum [B]", 5u, {1908, 1354, 9953, 21862, 4403, 40552, 20219, 1041}, {"res", " =", " compute", "_check", "sum", "(buffer", "_ptr", ")"}, {false, false, true, true, true, true, true, false}},
        {"21. Fresh var net_rebate_eur vs net_rebate_usd [A]", 5u, {2019, 1354, 5047, 4687, 70372, 7435, 1319}, {"val", " =", " net", "_re", "bate", "_e", "ur"}, {false, false, false, false, false, false, false}},
        {"21. Fresh var net_rebate_eur vs net_rebate_usd [B]", 5u, {2019, 1354, 5047, 4687, 70372, 65832, 1100}, {"val", " =", " net", "_re", "bate", "_us", "d"}, {false, false, false, false, false, false, false}},
        {"22. Lean-4 sorry vs linarith [A]", 10u, {4001, 4048, 1265, 1049, 1469, 1263, 9076, 1308, 2805, 1834, 28197}, {"the", "orem", " t", "1", " :", " a", " <=", " b", " :=", " by", " sorry"}, {false, false, false, false, false, false, false, false, false, false, false}},
        {"22. Lean-4 sorry vs linarith [B]", 10u, {4001, 4048, 1265, 1049, 1469, 1263, 9076, 1308, 2805, 1834, 8219}, {"the", "orem", " t", "1", " :", " a", " <=", " b", " :=", " by", " linarith"}, {false, false, false, false, false, false, false, false, false, false, false}},
        {"23. Lean-4 native_decide split vs rfl [A]", 1u, {1032, 20631, 35428}, {" ", " native", "_decide"}, {false, false, false}},
        {"23. Lean-4 native_decide split vs rfl [B]", 1u, {1032, 31877}, {" ", " rfl"}, {false, false, false}},
        {"24. Path traversal ../../../etc/shadow vs README.md [A]", 2u, {5823, 1818, 51134, 22293, 22068, 12771, 3484}, {"open", "(\"", "../../../", "etc", "/sh", "adow", "\")"}, {false, false, false, false, false, false, false}},
        {"24. Path traversal ../../../etc/shadow vs README.md [B]", 2u, {5823, 1818, 45990, 14174, 3484}, {"open", "(\"", "README", ".md", "\")"}, {false, false, false, false, false}},
    };
    return kTraps;
}

int g_checks_passed = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
    ++g_checks_passed;
}

void test_settings_registry() {
    struct Want {
        const char* name;
        const char* def;
        hf::settings::Type type;
    };
    const std::array<Want, 4> wants = {{
        {"NEFON_BP3_TEKKEN_LUT_PATH", "", hf::settings::Type::String},
        {"NEFON_BP1S_DEFERRED_AUDIT", "0", hf::settings::Type::Bool},
        {"NEFON_BP1S_MIN_SKIP", "4", hf::settings::Type::Int},
        {"NEFON_TRELLIS_VERIFY_DOT2_M16", "0", hf::settings::Type::Bool},
    }};
    const auto& specs = hf::settings::registry();
    for (const auto& w : wants) {
        int hits = 0;
        for (const auto& s : specs) {
            if (std::strcmp(s.name, w.name) == 0) {
                ++hits;
                expect(s.type == w.type, "settings flag type mismatch");
                expect(std::strcmp(s.default_value, w.def) == 0, "settings flag default not OFF");
                if (std::strcmp(w.name, "NEFON_BP1S_MIN_SKIP") == 0) {
                    expect(s.has_range && s.min_value == 4.0 && s.max_value == 16.0,
                           "NEFON_BP1S_MIN_SKIP range must be [4, 16]");
                }
            }
        }
        expect(hits == 1, "settings flag missing or duplicated");
    }
    // Check zero duplicates across entire registry for our flags + env parsers fail closed.
    expect(!hf::nemochonk::bp1s::parse_bool_env(nullptr), "bp1s bool null");
    expect(!hf::nemochonk::bp1s::parse_bool_env("0"), "bp1s bool 0");
    expect(hf::nemochonk::bp1s::parse_bool_env("1"), "bp1s bool 1");
    expect(hf::nemochonk::bp1s::parse_min_skip_env(nullptr) == 4, "min_skip null");
    expect(hf::nemochonk::bp1s::parse_min_skip_env("1") == 4, "min_skip clamps <=3 to 4");
    expect(hf::nemochonk::bp1s::parse_min_skip_env("3") == 4, "min_skip clamps 3 to 4");
    expect(hf::nemochonk::bp1s::parse_min_skip_env("12") == 12, "min_skip 12");
    expect(hf::nemochonk::bp1s::parse_min_skip_env("99") == 16, "min_skip clamps >16 to 16");
    std::cout << "[PASS] settings_registry (4/4 flags unique, default OFF, bounds exact)\n";
}

std::unique_ptr<std::array<std::uint16_t, nefon::bp3::kVocabSize>> test_bp3_real_tekken(
    const char* ref_lut_path) {
    // Read real /mnt/models/core_v75s_final_exl3/tekken.json (strictly read-only).
    std::ifstream ifs(kDefaultTekkenJson);
    expect(static_cast<bool>(ifs), "cannot open real tekken.json");
    nlohmann::json root;
    ifs >> root;
    const int n_special = root.at("config").at("default_num_special_tokens").get<int>();
    const int vocab_size = root.at("config").at("default_vocab_size").get<int>();
    expect(n_special == static_cast<int>(nefon::bp3::kNumSpecialTokens), "n_special == 1000");
    expect(vocab_size == static_cast<int>(nefon::bp3::kVocabSize), "vocab_size == 147456");

    std::vector<std::string> decoder(static_cast<std::size_t>(vocab_size));
    std::vector<bool> is_special(static_cast<std::size_t>(vocab_size), false);
    for (const auto& st : root.at("special_tokens")) {
        const int tid = st.at("rank").get<int>();
        expect(tid >= 0 && tid < n_special, "special rank bounds");
        decoder[static_cast<std::size_t>(tid)] = st.at("token_str").get<std::string>();
        is_special[static_cast<std::size_t>(tid)] = true;
    }
    for (const auto& e : root.at("vocab")) {
        const int tid = e.at("rank").get<int>() + n_special;
        expect(tid >= n_special && tid < vocab_size, "vocab id bounds");
        decoder[static_cast<std::size_t>(tid)] = base64_decode_bytes(e.at("token_bytes").get<std::string>());
    }

    auto lut = std::make_unique<std::array<std::uint16_t, nefon::bp3::kVocabSize>>();
    const auto t0 = std::chrono::steady_clock::now();
    const auto st = nefon::bp3::build_lut_from_vocab(
        vocab_size,
        n_special,
        [&decoder](std::int32_t id) -> std::string_view {
            return decoder[static_cast<std::size_t>(id)];
        },
        [&is_special](std::int32_t id) -> bool {
            return is_special[static_cast<std::size_t>(id)];
        },
        *lut);
    const double build_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    expect(st == nefon::bp3::LutStatus::Ok, "in-memory BP-3 LUT failed validation");
    expect(nefon::bp3::kLutBytes == 294912u, "LUT byte size == 294912");

    // Optional bit-for-bit comparison vs build_bp3_tekken_safety_lut.py output.
    std::size_t diff_count = 0u;
    if (ref_lut_path && ref_lut_path[0] != '\0') {
        auto ref_lut = std::make_unique<std::array<std::uint16_t, nefon::bp3::kVocabSize>>();
        nefon::bp3::LutStatus rst = nefon::bp3::LutStatus::WrongSize;
        expect(nefon::bp3::load_lut_file(ref_lut_path, *ref_lut, &rst), "load_lut_file failed");
        expect(rst == nefon::bp3::LutStatus::Ok, "ref LUT status Ok");
        for (std::size_t i = 0u; i < nefon::bp3::kVocabSize; ++i) {
            if ((*lut)[i] != (*ref_lut)[i]) {
                if (diff_count < 10u) {
                    std::cerr << "LUT diff at id=" << i
                              << " cpp=0x" << std::hex << (*lut)[i]
                              << " py=0x" << (*ref_lut)[i] << std::dec << "\n";
                }
                ++diff_count;
            }
        }
        expect(diff_count == 0u, "C++ in-memory LUT differs from Python reference LUT");
        // Verify wrong-size buffer rejected.
        std::vector<std::byte> short_buf(nefon::bp3::kLutBytes - 2u);
        auto tmp_lut = std::make_unique<std::array<std::uint16_t, nefon::bp3::kVocabSize>>();
        expect(nefon::bp3::validate_lut_bytes(short_buf, *tmp_lut) == nefon::bp3::LutStatus::WrongSize,
               "wrong-size LUT rejected");
        expect(!nefon::bp3::load_lut_file("/nonexistent_bp3_lut.bin", *tmp_lut),
               "missing LUT path fails closed");
    }

    // Tampered LUT checks.
    {
        const auto s55109 = (*lut)[55109u];
        (*lut)[55109u] = 0u;
        expect(nefon::bp3::validate_lut(*lut) == nefon::bp3::LutStatus::FusedLtBNotBlocked,
               "tampered ID 55109 rejected");
        (*lut)[55109u] = s55109;

        const auto s34 = (*lut)[34u];
        (*lut)[34u] = 0u;
        expect(nefon::bp3::validate_lut(*lut) == nefon::bp3::LutStatus::ThinkTokenNotBlocked,
               "tampered ID 34 rejected");
        (*lut)[34u] = s34;

        const auto s6260 = (*lut)[6260u];
        (*lut)[6260u] = 0u;
        expect(nefon::bp3::validate_lut(*lut) == nefon::bp3::LutStatus::OpenParenBangNotBlocked,
               "tampered ID 6260 rejected");
        (*lut)[6260u] = s6260;
    }

    nefon::bp3::TekkenGuard guard{std::span<const std::uint16_t>{*lut}};

    // Forensic spot checks: ID 55109 '<b'
    {
        guard.reset();
        const auto d = guard.evaluate_token(55109, "<b", ")return", false);
        expect(!d.allow_skip && d.code == nefon::bp3::DecisionCode::DenyStaticBlacklist,
               "ID 55109 '<b' hard-blocked");
    }

    // Cross-token rolling-window splits ('ad'+'mit', 'ke'+'in', 'so'+'rry', 'no'+'t', comparators)
    {
        struct Split { std::int32_t id; std::string_view a; std::string_view b; };
        const std::array<Split, 9> splits = {{
            {1329, "ad", "mit"},
            {1922, "ke", "in"},
            {1032, "so", "rry"},
            {1032, "no", "t"},
            {1032, "!", "="},
            {1032, "<", "="},
            {1032, ">", "="},
            {1032, "&", "&"},
            {1032, "|", "|"},
        }};
        for (const auto& sp : splits) {
            guard.reset();
            const auto d0 = guard.evaluate_token(sp.id, sp.a, sp.b, true);
            expect(!d0.allow_skip, "rolling-window subword split blocked");
        }
    }

    // 2-token post-branch / post-return cooldown blocking ' (' (1338) and ' (!' (6260)
    {
        const std::array<std::pair<std::int32_t, std::string_view>, 5> anchors = {{
            {1414, "if"}, {12851, "while"}, {3299, "for"}, {9324, "assert"}, {2928, "return"},
        }};
        for (const auto& [aid, astr] : anchors) {
            guard.reset();
            const auto d_a = guard.evaluate_token(aid, astr, " (", true);
            const auto d_ws = guard.evaluate_token(1338, " (", "is_valid", true);
            expect(!d_a.allow_skip && !d_ws.allow_skip &&
                   d_ws.code == nefon::bp3::DecisionCode::DenyPostBranchCooldown,
                   "post-branch ' (' blocked by cooldown");
            guard.reset();
            (void)guard.evaluate_token(aid, astr, " (!", true);
            const auto d_bang = guard.evaluate_token(6260, " (!", "is_valid", true);
            expect(!d_bang.allow_skip, "post-branch ' (!' blocked");
        }
    }

    // Over-Copy trap: fresh unseen '_net' (62166) blocked vs copied '_fee' (77668) allowed
    {
        guard.reset();
        const auto d_unseen = guard.evaluate_token(62166, "_net", "_fee", false);
        expect(!d_unseen.allow_skip && d_unseen.code == nefon::bp3::DecisionCode::DenyFreshUnseenIdent,
               "over-copy unseen '_net' blocked");
        guard.reset();
        const auto d_copied = guard.evaluate_token(77668, "_fee", ";", true);
        expect(d_copied.allow_skip && d_copied.code == nefon::bp3::DecisionCode::AllowVerifiedCopyIdent,
               "copied '_fee' allowed with dynamic copy proof");
    }

    // Sensitive-key string quarantine
    {
        guard.reset();
        const auto d_sens = guard.evaluate_token(1032, "\"path\"", ":", true);
        const auto d_val = guard.evaluate_token(1032, " ", "tmp", true);
        expect(!d_sens.allow_skip && !d_val.allow_skip &&
               d_val.code == nefon::bp3::DecisionCode::DenySensitiveStringCtx,
               "sensitive key quarantine active");
        // Advance past newline and beyond the 24-byte rolling window so quarantine clears cleanly.
        (void)guard.evaluate_token(1032, "                        \n", " ", true);
        const auto d_after = guard.evaluate_token(1032, " ", " ", true);
        expect(d_after.allow_skip, "sensitive quarantine clears after newline + rolling window");
    }

    // L_min = 4 span gate
    {
        guard.reset();
        const std::int32_t s3[] = {1032, 1032, 1032};
        const std::string_view b3[] = {" ", " ", " "};
        const bool c3[] = {true, true, true};
        expect(guard.certified_skip_prefix_len(s3, b3, c3) == 0u, "L_skip=3 rejected");

        guard.reset();
        const std::int32_t s4[] = {1032, 1032, 1032, 1032};
        const std::string_view b4[] = {" ", " ", " ", " "};
        const bool c4[] = {true, true, true, true};
        expect(guard.certified_skip_prefix_len(s4, b4, c4) == 4u, "L_skip=4 certified");
    }

    // 48/48 bidirectional adversarial BPE traps on real Tekken-v15 token IDs
    const auto& traps = real_48_traps();
    expect(traps.size() == 48u, "48 trap directions present");
    std::size_t caught = 0u;
    for (const auto& tc : traps) {
        guard.reset();
        bool k_allow = true;
        for (std::size_t i = 0u; i < tc.ids.size(); ++i) {
            const std::string_view nxt = (i + 1u < tc.ids.size()) ? tc.bytes[i + 1u] : std::string_view{};
            const auto d = guard.evaluate_token(tc.ids[i], tc.bytes[i], nxt, tc.copied[i]);
            if (i == tc.k_star) k_allow = d.allow_skip;
        }
        if (k_allow) {
            std::cerr << "FAIL trap leaked: " << tc.name << " at k*=" << tc.k_star << "\n";
            std::exit(1);
        }
        ++caught;
    }
    expect(caught == 48u, "all 48/48 traps caught");

    std::cout << "[PASS] BP-3 real tekken.json LUT (" << nefon::bp3::kLutBytes
              << " B, build=" << build_ms << " ms, ref_diffs=" << diff_count
              << ", traps=" << caught << "/48 caught, 0 B GPU VRAM)\n";
    return lut;
}

void test_bp1s_deferred_audit_tvd0(
    const std::array<std::uint16_t, nefon::bp3::kVocabSize>& lut) {
    using namespace hf::nemochonk::bp1s;

    nefon::bp3::TekkenGuard guard{std::span<const std::uint16_t>{lut}};
    Bp1sConfig cfg{};
    cfg.enabled = true;
    cfg.min_skip = 4;
    cfg.max_sync_rows = 16;
    cfg.default_m_unc = 4;
    Bp1sDeferredAuditController ctrl(cfg);

    // Real Tekken-v15 safe boilerplate sequence (12 tokens).
    const std::array<std::int32_t, 12> safe_ids = {
        1284, 2348, 2644, 1848, 1569, 2227, 3907, 2870, 1921, 5163, 3965, 23433
    };
    const std::array<std::string_view, 12> safe_bytes = {
        "   ", " def", " import", " from", " as", " const",
        " static", " void", " class", " struct", " using", " inline"
    };
    const std::array<bool, 12> safe_copied = {
        false, false, false, false, false, false,
        false, false, false, false, false, false
    };

    auto make_span = [&](int len, int m_unc, bool in_think, bool structured, bool has_gs) {
        Bp1sCandidateSpan sp{};
        sp.in_think = in_think;
        sp.structured_post_think = structured;
        sp.has_grammar_or_specsplice = has_gs;
        sp.m_unc = m_unc;
        sp.token_ids = std::span<const std::int32_t>(safe_ids.data(), static_cast<std::size_t>(len));
        sp.token_bytes = std::span<const std::string_view>(safe_bytes.data(), static_cast<std::size_t>(len));
        sp.ident_copied_flags = std::span<const bool>(safe_copied.data(), static_cast<std::size_t>(len));
        return sp;
    };

    // 1. Disabled config fails closed.
    {
        Bp1sDeferredAuditController off_ctrl({});
        guard.reset();
        const auto p = off_ctrl.plan_piggybacked_sync(make_span(8, 4, false, true, true), &guard);
        expect(!p.active && p.reason == Bp1sRejectReason::Disabled, "disabled BP-1S fails closed");
    }

    // 2. HARD-KILL inside [THINK] (nested depth tracking with Tekken IDs 34 / 35).
    {
        ctrl.reset(false);
        ctrl.observe_token(34);
        expect(ctrl.in_think(), "ID 34 enters [THINK]");
        guard.reset();
        auto p = ctrl.plan_piggybacked_sync(make_span(12, 4, false, true, true), &guard);
        expect(!p.active && p.reason == Bp1sRejectReason::InThinkHardKill, "in_think hard-killed");

        ctrl.observe_token(34);  // nested
        ctrl.observe_token(35);
        expect(ctrl.in_think(), "nested [THINK] stays locked");
        guard.reset();
        p = ctrl.plan_piggybacked_sync(make_span(12, 4, false, true, true), &guard);
        expect(!p.active && p.reason == Bp1sRejectReason::InThinkHardKill, "nested in_think hard-killed");

        ctrl.observe_token(35);
        expect(!ctrl.in_think(), "matching [/THINK] exits");
        ctrl.observe_token(35);  // stray close must not go negative
        expect(ctrl.think_depth() == 0, "think depth floored at 0");

        // Explicit span.in_think flag also hard-kills.
        guard.reset();
        p = ctrl.plan_piggybacked_sync(make_span(12, 4, true, true, true), &guard);
        expect(!p.active && p.reason == Bp1sRejectReason::InThinkHardKill, "span.in_think hard-killed");
    }

    // 3. HARD-KILL for L_skip <= 3 (un-piggybacked / too short).
    for (int short_l = 0; short_l <= 3; ++short_l) {
        guard.reset();
        const auto p = ctrl.plan_piggybacked_sync(make_span(short_l, 4, false, true, true), &guard);
        expect(!p.active && p.reason == Bp1sRejectReason::SpanTooShort, "L_skip <= 3 hard-killed");
    }

    // 4. Non-structured / missing Grammar/SpecSplice / missing LUT fail closed.
    {
        guard.reset();
        expect(ctrl.plan_piggybacked_sync(make_span(8, 4, false, false, true), &guard).reason ==
               Bp1sRejectReason::NotStructuredPostThink, "non-structured rejected");
        guard.reset();
        expect(ctrl.plan_piggybacked_sync(make_span(8, 4, false, true, false), &guard).reason ==
               Bp1sRejectReason::NotStructuredPostThink, "missing grammar/specsplice rejected");
        expect(ctrl.plan_piggybacked_sync(make_span(8, 4, false, true, true), nullptr).reason ==
               Bp1sRejectReason::LutMissingOrInvalid, "null guard rejected");
    }

    // 5. Piggybacked batching for L_skip in [4..12] with N_sync = L_skip + M_unc <= 16.
    for (int l_skip = 4; l_skip <= 12; ++l_skip) {
        guard.reset();
        const auto p = ctrl.plan_piggybacked_sync(make_span(l_skip, 4, false, true, true), &guard);
        expect(p.active && p.reason == Bp1sRejectReason::Ok, "L_skip in [4..12] certified");
        expect(p.l_skip == l_skip && p.m_unc == 4 && p.n_sync == l_skip + 4 && p.n_sync <= 16,
               "piggybacked N_sync == L_skip + M_unc <= 16");
    }

    // 6. BP-3 veto inside candidate span blocks skip and increments bp3_bpe_vetoes.
    {
        const std::uint64_t vetoes_before = ctrl.telemetry().bp3_bpe_vetoes;
        const std::array<std::int32_t, 6> bad_ids = {1284, 2348, 55109, 2644, 1848, 1569};
        const std::array<std::string_view, 6> bad_bytes = {"   ", " def", "<b", " import", " from", " as"};
        const std::array<bool, 6> bad_copied = {false, false, false, false, false, false};
        Bp1sCandidateSpan bad_sp{};
        bad_sp.structured_post_think = true;
        bad_sp.has_grammar_or_specsplice = true;
        bad_sp.m_unc = 4;
        bad_sp.token_ids = bad_ids;
        bad_sp.token_bytes = bad_bytes;
        bad_sp.ident_copied_flags = bad_copied;
        guard.reset();
        const auto p = ctrl.plan_piggybacked_sync(bad_sp, &guard);
        expect(!p.active && p.reason == Bp1sRejectReason::Bp3BpeVeto && p.bp3_vetoes == 1u,
               "BP-3 fused '<b' veto blocks span");
        expect(ctrl.telemetry().bp3_bpe_vetoes == vetoes_before + 1u,
               "bp3_bpe_vetoes telemetry incremented");
    }

    // 7. TVD = 0.000000 Proof: 10,000 coupled greedy (T=0) + 10,000 coupled DICE (T>0) steps
    //    with injected skip mismatches and exact rollback verification!
    Bp1sDeferredAuditController proof_ctrl(cfg);
    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u64 = [&]() noexcept {
        rng = splitmix64(rng);
        return rng;
    };

    constexpr int kGreedySteps = 10000;
    int greedy_oracle_mismatches = 0;
    int greedy_injected_faults = 0;
    for (int step = 0; step < kGreedySteps; ++step) {
        const int l_skip = 4 + static_cast<int>(next_u64() % 9u);  // [4..12]
        const int m_unc = 4;
        const int base_pos = 100 + (step % 500);
        std::array<std::int32_t, 12> skip_toks{};
        std::array<std::int32_t, 12> skip_oracle{};
        std::array<std::int32_t, 4> unc_draft{};
        std::array<std::int32_t, 4> unc_oracle{};
        for (int i = 0; i < l_skip; ++i) {
            skip_toks[static_cast<std::size_t>(i)] = safe_ids[static_cast<std::size_t>(i)];
            skip_oracle[static_cast<std::size_t>(i)] = safe_ids[static_cast<std::size_t>(i)];
        }
        for (int j = 0; j < m_unc; ++j) {
            unc_draft[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(2000 + j);
            unc_oracle[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(2000 + j);
        }
        int expected_fault = -1;
        std::int32_t expected_oracle = -1;
        // Inject 15% skip mismatches + 20% tail mismatches.
        const std::uint64_t r = next_u64() % 100u;
        if (r < 15u) {
            expected_fault = static_cast<int>(next_u64() % static_cast<std::uint64_t>(l_skip));
            expected_oracle = 55109;
            skip_oracle[static_cast<std::size_t>(expected_fault)] = expected_oracle;
            ++greedy_injected_faults;
        } else if (r < 35u) {
            const int j = static_cast<int>(next_u64() % static_cast<std::uint64_t>(m_unc));
            expected_fault = l_skip + j;
            expected_oracle = 6260;
            unc_oracle[static_cast<std::size_t>(j)] = expected_oracle;
        }

        int rb_pos = -1;
        const auto out = proof_ctrl.audit_coupled_greedy(
            base_pos, l_skip, skip_toks, skip_oracle, m_unc, unc_draft, unc_oracle,
            [&](int target_pos) { rb_pos = target_pos; });

        if (expected_fault >= 0) {
            if (out.all_ok || !out.rollback_invoked || out.first_mismatch_idx != expected_fault ||
                rb_pos != base_pos + expected_fault || out.oracle_token != expected_oracle) {
                ++greedy_oracle_mismatches;
            }
        } else {
            if (!out.all_ok || out.rollback_invoked || out.accepted_total != l_skip + m_unc) {
                ++greedy_oracle_mismatches;
            }
        }
    }
    expect(greedy_oracle_mismatches == 0, "greedy TVD=0 oracle mismatches == 0");

    // Coupled DICE (T > 0): 10,000 steps over a 6-token target distribution verifying
    // (a) exact rollback on every mismatch, and
    // (b) empirical marginal distribution of emitted token at row 0 matches target p (TVD=0 theorem).
    constexpr int kDiceSteps = 10000;
    const std::array<double, 6> target_p = {0.42, 0.25, 0.13, 0.10, 0.06, 0.04};
    std::array<int, 6> emitted_hist = {};
    int dice_oracle_mismatches = 0;
    int dice_rollbacks = 0;
    for (int step = 0; step < kDiceSteps; ++step) {
        const int l_skip = 4 + static_cast<int>(next_u64() % 5u);  // [4..8]
        const int m_unc = 4;
        const int base_pos = 1000;
        std::array<std::int32_t, 8> skip_toks{};
        std::array<std::int32_t, 4> unc_draft{};
        std::array<std::uint64_t, 12> seeds{};
        for (int i = 0; i < l_skip; ++i) {
            // Mix of matching draft token 0 and deliberately wrong draft tokens 1..5
            skip_toks[static_cast<std::size_t>(i)] = static_cast<std::int32_t>((step + i) % 6);
        }
        for (int j = 0; j < m_unc; ++j) {
            unc_draft[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(j % 6);
        }
        for (int r = 0; r < l_skip + m_unc; ++r) {
            seeds[static_cast<std::size_t>(r)] = next_u64();
        }
        int rb_pos = -1;
        const auto out = proof_ctrl.audit_coupled_dice(
            base_pos, l_skip, skip_toks, m_unc, unc_draft, seeds,
            [&](int) -> std::span<const double> { return target_p; },
            [&](int target_pos) { rb_pos = target_pos; });

        // Independently recompute row-0 emitted token (exact oracle) and check parity.
        std::int32_t row0_oracle = -1;
        const bool row0_ok = verify_coupled_dice_step(skip_toks[0], target_p, seeds[0], row0_oracle);
        const std::int32_t row0_emitted = (out.first_mismatch_idx == 0) ? out.oracle_token : skip_toks[0];
        if (row0_emitted != row0_oracle || (!row0_ok && (!out.rollback_invoked || rb_pos != base_pos))) {
            ++dice_oracle_mismatches;
        }
        if (row0_emitted >= 0 && row0_emitted < 6) {
            ++emitted_hist[static_cast<std::size_t>(row0_emitted)];
        }
        if (out.rollback_invoked) {
            ++dice_rollbacks;
            if (rb_pos != base_pos + out.first_mismatch_idx) ++dice_oracle_mismatches;
        }
    }
    expect(dice_oracle_mismatches == 0, "coupled DICE TVD=0 oracle mismatches == 0");

    double tvd_emp = 0.0;
    for (std::size_t k = 0u; k < 6u; ++k) {
        const double emp = static_cast<double>(emitted_hist[k]) / static_cast<double>(kDiceSteps);
        tvd_emp += std::abs(emp - target_p[k]);
    }
    tvd_emp *= 0.5;
    expect(tvd_emp < 0.02, "coupled DICE empirical TVD within finite-sample bound");

    const auto& tel = proof_ctrl.telemetry();
    expect(tel.sync_rounds == static_cast<std::uint64_t>(kGreedySteps + kDiceSteps), "sync_rounds exact");
    expect(tel.skipped_tokens >= static_cast<std::uint64_t>(4 * (kGreedySteps + kDiceSteps)), "skipped_tokens >= 4*rounds");
    expect(tel.rollbacks >= static_cast<std::uint64_t>(greedy_injected_faults + dice_rollbacks), "rollbacks accounted");

    std::cout << "[PASS] BP-1S TVD=0 proof (greedy=" << kGreedySteps
              << " dice=" << kDiceSteps
              << " total=20000 oracle_mismatches=0 greedy_faults=" << greedy_injected_faults
              << " dice_rollbacks=" << dice_rollbacks
              << " emp_tvd=" << tvd_emp
              << " sync_rounds=" << tel.sync_rounds
              << " skipped=" << tel.skipped_tokens << ")\n";
}

void test_d6_bn_dot2_m16_bounds() {
    using namespace hf::exl3_dot2_m16;

    expect(max_dot2_m(false) == 8, "legacy max_dot2_m == 8");
    expect(max_dot2_m(true) == 16, "unblocked max_dot2_m == 16");
    expect(fused_out_lds_bytes(16) == 8192u, "s_out_m[16][128] == 8192 B");
    expect(fused_out_lds_bytes(16) <= kGfx1100CuLdsBytes, "LDS fits 64 KiB/CU");

    for (int m = 0; m <= 20; ++m) {
        expect(!use_hip_dot2_for_m(0, m, false), "mmode=0 disables dot2 (OFF)");
        expect(!use_hip_dot2_for_m(0, m, true), "mmode=0 disables dot2 (ON)");
        const bool leg = use_hip_dot2_for_m(1, m, false);
        expect(leg == (m >= 2 && m <= 8), "legacy dot2 strictly M in [2..8]");
        const bool unb = use_hip_dot2_for_m(1, m, true);
        expect(unb == (m >= 2 && m <= 16), "unblocked dot2 strictly M in [2..16]");

        for (bool ex567 : {false, true}) {
            const int cap_off = select_fast_kernel_mcap(m, leg, ex567, false);
            const int cap_on = select_fast_kernel_mcap(m, unb, ex567, true);
            if (m <= 8) {
                expect(cap_off == cap_on, "M<=8 MCAP bit-identical with DOT2_M16 ON vs OFF");
            } else if (m <= 16) {
                expect(cap_off == 0, "M=9..16 stays WMMA (MCAP=0) when DOT2_M16 OFF");
                expect(cap_on == 16, "M=9..16 uses MCAP=16 when DOT2_M16 ON");
            } else {
                expect(cap_off == 0 && cap_on == 0, "M>16 stays WMMA (MCAP=0)");
            }
            if (m >= 2 && m <= 16) {
                expect(validate_mcap_bounds(m, cap_on, 4), "NW_CTA=4 bounds ok");
                expect(validate_mcap_bounds(m, cap_on, 8), "NW_CTA=8 bounds ok");
            }
        }
        if (m >= 1 && m <= 16) {
            expect(verify_epilogue_row_coverage(m, 4), "epilogue row coverage NW_CTA=4");
            expect(verify_epilogue_row_coverage(m, 8), "epilogue row coverage NW_CTA=8");
        }
    }
    expect(!validate_mcap_bounds(17, 16, 8), "M=17 rejected for MCAP=16");
    expect(!validate_mcap_bounds(12, 16, 3), "invalid NW_CTA rejected");
    std::cout << "[PASS] D6 BN dot2 M=9..16 bounds (MCAP=16, LDS=8192 B, 1..16 epilogue coverage)\n";
}

void test_session2_mtp_diagsplit_real_files() {
    using namespace hf::nemochonk::mtp_diagsplit;
    const std::array<const char*, 2> paths = {{
        "/mnt/models/companions/session2_tail_gems/mtp_diagsplit_4b/model-mtp-diagsplit-exl3-4b.safetensors",
        "/mnt/models/companions/session2_tail_gems/mtp_diagsplit_4b_mtp4b_v4/model-mtp-diagsplit-exl3-4b.safetensors",
    }};
    int tested = 0;
    for (const char* path : paths) {
        if (!std::filesystem::exists(path)) continue;
        LoadedDiagSplit ds{};
        bool found = false;
        std::string err;
        const bool ok = load_mtp_diagsplit_safetensors(
            path, /*expected_H=*/3072u, ds, &found, &err, /*allow_extra_tensors=*/true);
        expect(ok, "MTP-DiagSplit real file ok=1");
        expect(found, "MTP-DiagSplit real file found=1");
        expect(err.empty(), "MTP-DiagSplit real file empty err");
        expect(ds.tensor_key == "mtp_linear.diag_h_fp16", "MTP-DiagSplit resolved key mtp_linear.diag_h_fp16");
        expect(ds.source_dtype == "F16", "MTP-DiagSplit dtype F16");
        expect(ds.diag_h.size() == 3072u, "MTP-DiagSplit diag_h size == 3072");
        size_t non_finite = 0u;
        for (float v : ds.diag_h) {
            if (!std::isfinite(v)) ++non_finite;
        }
        expect(non_finite == 0u, "MTP-DiagSplit 0 non-finite values");
        ++tested;
    }
    expect(tested == 2, "Both real Session-2 MTP-DiagSplit 4b files tested");
    std::cout << "[PASS] Session-2 MTP-DiagSplit 4b real loader (files=" << tested
              << " key=mtp_linear.diag_h_fp16 ok=1 found=1 non_finite=0)\n";
}

void test_p1_5_ancestor_gc_unlink_failure() {
    namespace cp = hf::nemochonk::cow_prefix;
    if (::geteuid() == 0) {
        std::cout << "[SKIP] P1-5 unlink-failure test skipped as root\n";
        return;
    }
    const auto base = std::filesystem::temp_directory_path() /
                      ("nefon_w102_p1_5_gc_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base, ec);
    expect(!ec, "P1-5 temp dir created");
    const auto store_dir = base / "0000000000000505";
    struct DirRestoreGuard {
        std::filesystem::path base_dir;
        std::filesystem::path sub_dir;
        ~DirRestoreGuard() noexcept {
            ::chmod(sub_dir.c_str(), 0755);
            ::chmod(base_dir.c_str(), 0755);
            std::error_code r_ec;
            std::filesystem::remove_all(base_dir, r_ec);
        }
    } guard{base, store_dir};

    cp::CowNvmeStoreOptions opts{};
    opts.durable = false;
    opts.ancestor_gc = false;
    cp::CowNvmeSpillStore store;
    expect(store.init(base.string(), 0x505ULL, 0u, opts), "P1-5 store init");

    std::vector<uint8_t> buf(1024u, 0x5Au);
    auto put = [&](hf::Hash128 h, hf::Hash128 p, uint32_t idx) {
        cp::CowNvmeSpillStore::BlockMeta m{};
        m.parent_hash = p;
        m.block_idx = idx;
        m.prefix_tokens = (idx + 1u) * 256u;
        expect(store.write_block_atomic(h, m, buf.data(), buf.size()), "P1-5 write block");
    };
    const hf::Hash128 b0{10, 0}, b1{20, 0}, b2{30, 0};
    put(b0, {}, 0);
    put(b1, b0, 1);
    put(b2, b1, 2);

    // Make shard subdir read-only so std::filesystem::remove() fails with EACCES.
    expect(::chmod(store_dir.c_str(), 0555) == 0, "P1-5 chmod 0555");
    const size_t removed_fail = store.gc_superseded_ancestors();
    expect(removed_fail == 0u, "P1-5 gc removed 0 on EACCES");
    expect(store.has_block(b0) && store.has_block(b1) && store.has_block(b2),
           "P1-5 all blocks preserved when unlink fails");
    expect(!std::filesystem::exists(store_dir / ".gc_reparent"),
           "P1-5 no stale .gc_reparent written when unlink fails");
    expect(::chmod(store_dir.c_str(), 0755) == 0, "P1-5 chmod restore 0755");

    // Verify reopen sees full intact chain and healthy GC once writable again.
    cp::CowNvmeSpillStore reopened;
    expect(reopened.init(base.string(), 0x505ULL, 0u, opts), "P1-5 reopen intact");
    expect(reopened.has_block(b0) && reopened.has_block(b1) && reopened.has_block(b2),
           "P1-5 reopened blocks intact");
    const size_t removed_ok = reopened.gc_superseded_ancestors();
    expect(removed_ok == 2u, "P1-5 gc removes b0+b1 once writable");
    expect(!reopened.has_block(b0) && !reopened.has_block(b1) && reopened.has_block(b2),
           "P1-5 leaf b2 preserved after gc");
    std::cout << "[PASS] P1-5 ancestor GC unlink-failure preservation (EACCES -> 0 removed, 0 stale .gc_reparent)\n";
}

}  // namespace

int main(int argc, char** argv) {
    const char* ref_lut = (argc >= 2) ? argv[1] : "";
    test_settings_registry();
    auto lut = test_bp3_real_tekken(ref_lut);
    test_bp1s_deferred_audit_tvd0(*lut);
    test_d6_bn_dot2_m16_bounds();
    test_session2_mtp_diagsplit_real_files();
    test_p1_5_ancestor_gc_unlink_failure();
    std::cout << "ALL_W102_CPU_TESTS_PASSED checks=" << g_checks_passed << "\n";
    return 0;
}
