#include "nemochonk_turn_anchor_rewind.hpp"
#include "nemochonk_cow_prefix_arena.hpp"
#include "settings_registry.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

using namespace hf::nemochonk;
using hf::ReasoningRestoreCache;
using nlohmann::json;
namespace ta = hf::nemochonk::turn_anchor;
namespace cp = hf::nemochonk::cow_prefix;
namespace fs = std::filesystem;

static int passed;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + " " #x); ++passed; } while (0)

static void init(TekkenTokenizer& tok) {
    json data;
    data["config"] = {{"default_num_special_tokens", 1000}, {"default_vocab_size", 1256}, {"version", "v15"}};
    int rank = 0;
    for (auto tag : {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]",
                     "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]",
                     "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[THINK]", "[/THINK]",
                     "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"}) {
        data["special_tokens"].push_back({{"rank", rank++}, {"token_str", tag}});
    }
    const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 256; ++i) {
        std::string b64 = "AA==";
        b64[0] = alphabet[i >> 2];
        b64[1] = alphabet[(i & 3) << 4];
        data["vocab"].push_back({{"rank", i}, {"token_bytes", b64}});
    }
    tok.load_from_json_string(data.dump());
}

static json message(std::string role, json content) {
    return {{"role", role}, {"content", std::move(content)}};
}

static void turns(const TekkenTokenizer& tok, const Mistral5ChatEncoder& chat) {
    ta::TurnAnchorRewindRing ring;
    ChatEncodeOptions opts;
    json tools = json::array();
    json m = json::array({message("system", "instructions"), message("user", "hello")});
    auto run = [&](bool delta) {
        ta::TurnRender turn;
        turn.prepare(ring, tok, m, tools, opts, "", false);
        CHECK(turn.hit.exact_continue == delta);
        if (delta) CHECK(turn.hit.anchor_msg_count && turn.hit.anchor_msg_count < m.size());
        const auto ids = turn.render(chat, m, tools, opts);
        CHECK(ids == chat.render_tokens(m, tools, opts));
        turn.record(ring, ids);
        return ids.size();
    };
    const size_t first = run(false);
    m.push_back(message("assistant", "hi"));
    m.push_back(message("user", "next"));
    run(true);
    m.push_back({{"role","assistant"}, {"reasoning_content","think"}, {"content","result"}});
    m.push_back(message("user","again"));
    run(true);
    m[2]["content"] = "hi ";
    ta::TurnRender older;
    older.prepare(ring, tok, m, tools, opts, "", false);
    CHECK(older.hit.rewound && older.hit.rewind_pre_gen_pos == first);
    CHECK(older.render(chat, m, tools, opts) == chat.render_tokens(m, tools, opts));
    ReasoningRestoreCache cache;
    CHECK(!ring.confirm_rewind(older.hit, first - 1));
    CHECK(ring.stats_json(true, cache)["rewind_hits"] == 0);
    CHECK(ring.confirm_rewind(older.hit, first));
    CHECK(ring.stats_json(true, cache)["rewind_hits"] == 1);

    ring.clear();
    tools = json::parse(R"([{"function":{"name":"find","parameters":{}}}])");
    opts.effort_layout = {1, 1, 2};
    m.push_back(json::parse(R"({"role":"assistant","reasoning":"why","tool_calls":[
        {"id":"a","function":{"name":"find","arguments":"{\"z\":1, \"b\":2}"}},
        {"id":"b","function":{"name":"find","arguments":""}}]})"));
    run(false);
    m.push_back({{"role","tool"}, {"tool_call_id","b"}, {"content","second"}});
    m.push_back({{"role","tool"}, {"tool_call_id","a"}, {"content","first"}});
    run(true);
    ring.clear();
    run(false);
    m[6]["tool_calls"][0]["function"]["arguments"] = R"( { "b": 2, "z": 1 } )";
    m[6]["tool_calls"][1]["function"]["arguments"] = "{}";
    m.push_back(message("assistant","done"));
    m.push_back(message("user","continue"));
    opts.effort_layout.push_back(3);
    run(true);
    m.push_back(message("assistant","more"));
    m.push_back(message("user","go"));
    opts.effort_layout.push_back(3);
    auto miss = [&] {
        ta::TurnRender test;
        test.prepare(ring, tok, m, tools, opts, "", false);
        CHECK(!test.hit.matched);
        CHECK(test.render(chat, m, tools, opts) == chat.render_tokens(m, tools, opts));
    };
    opts.preserve_thinking = false;
    miss();
    opts.preserve_thinking = true;
    opts.effort_layout[0] = 2;
    miss();
    opts.effort_layout[0] = 1;
    tools[0]["function"]["name"] = "other";
    miss();
    tools[0]["function"]["name"] = "find";
    m[7]["tool_call_id"] = "c";
    miss();
    m[7]["tool_call_id"] = "b";
    m[6]["tool_calls"][0]["function"]["arguments"] = "{\"z\":9}";
    miss();
    ring.clear();
    std::vector<int64_t> large(500001, 7);
    for (int i = 0; i < 3; ++i) ring.record_anchor(i, m, large.size(), "", 0, large);
    CHECK(ring.size() == 1);
    large.resize(1000001);
    ring.record_anchor(42, m, large.size(), "", 0, large);
    CHECK(ring.size() == 1);
}

static void images(const TekkenTokenizer& tok, const Mistral5ChatEncoder& chat) {
    auto part = [](const char* uri) { return json{{"type","image_url"}, {"image_url",{{"url",uri}}}}; };
    json m = json::array({message("system","policy"), message("user",json::array({
        part("data:image/png;base64,QQ=="), part("data:image/png;base64,Qg==")}))});
    auto other = m;
    other[1]["content"][1] = part("https://example.invalid/a.png");
    CHECK(ReasoningRestoreCache::message_digest(m[1]) != ReasoningRestoreCache::message_digest(other[1]));
    auto session = ReasoningRestoreCache::fallback_session_hash(m);
    CHECK(session && session != ReasoningRestoreCache::fallback_session_hash(other));
    ReasoningRestoreCache cache;
    CHECK(cache.record_turn(m, "caption", {}, "look"));
    other.push_back(message("assistant","caption"));
    CHECK(cache.restore_messages(other) == 0);
    auto identical = m;
    identical.push_back(message("assistant","caption"));
    CHECK(cache.restore_messages(identical) == 1 && identical.back()["reasoning_content"] == "look");
    other = m;
    other[0]["content"] = "other policy";
    CHECK(session != ReasoningRestoreCache::fallback_session_hash(other));
    auto anth = json::parse(R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"QQ=="}})");
    CHECK(hf::rrc_detail::image_digest(anth) == hf::rrc_detail::image_digest(m[1]["content"][0]));
    anth["source"]["data"] = "Qw==";
    CHECK(hf::rrc_detail::image_digest(anth) != hf::rrc_detail::image_digest(m[1]["content"][0]));
    ta::TurnAnchorRewindRing ring;
    auto render = [&](ta::TurnRender* turn) {
        json clean = m;
        clean[1]["content"] = "IMG0\x1e" "IMG1\x1e" "describe";
        std::vector<int64_t> ids;
        ta::render_vision_tokens(chat, tok, clean, json::array(), {}, "IMG", turn, ids,
            [](size_t) { return 3u; }, [&](size_t i) {
                if (turn) turn->hit.images.push_back({ids.size(), i, 3});
                ids.insert(ids.end(), {100, int64_t(120 + i), 101});
            }, [](const auto&) {});
        return ids;
    };
    ta::TurnRender initial, next, changed;
    initial.prepare(ring, tok, m, json::array(), {}, "s", true);
    auto ids = render(&initial);
    CHECK(initial.hit.images.size() == 2);
    initial.record(ring, ids);
    m.push_back(message("assistant","two"));
    m.push_back(message("user","more"));
    CHECK(session == ReasoningRestoreCache::fallback_session_hash(m));
    next.prepare(ring, tok, m, json::array(), {}, "s", true);
    CHECK(next.hit.exact_continue);
    CHECK(render(&next) == render(nullptr));
    CHECK(next.hit.images.size() == 2);
    m[1]["content"][1] = part("data:image/png;base64,Qw==");
    changed.prepare(ring, tok, m, json::array(), {}, "s", true);
    CHECK(!changed.hit.matched);
}

static void persistence() {
    char dir[] = "/tmp/w105-rrc-XXXXXX";
    CHECK(::mkdtemp(dir));
    auto path = (fs::path(dir) / "conv.bin").string();
    ReasoningRestoreCache src, dst;
    json request = json::array({message("user","hello")});
    CHECK(src.record_turn(request, "a", {}, "reason"));
    CHECK(src.save_to_file(path));
    CHECK(src.record_turn(request, "b", {}, "second"));
    CHECK(src.save_to_file(path));
    CHECK(dst.load_from_file(path) && dst.size() == 2);
    request.push_back(message("assistant","a"));
    CHECK(dst.restore_messages(request) == 1 && request.back()["reasoning_content"] == "reason");
    std::ifstream in(path, std::ios::binary);
    std::string data(std::istreambuf_iterator<char>{in}, {});
    CHECK(data.substr(0,8) == "NEFONRRC");
    auto reject = [&](std::string bytes) {
        std::ofstream(path, std::ios::binary) << bytes;
        CHECK(!dst.load_from_file(path) && dst.size() == 2);
        ReasoningRestoreCache fresh;
        CHECK(!fresh.load_from_file(path) && fresh.size() == 0);
    };
    for (size_t i : {size_t(0), size_t(8), size_t(16), data.size()-1}) {
        auto bad = data;
        bad[i] ^= 1;
        reject(bad);
    }
    reject(data.substr(0, data.size()-1));
    reject(data.substr(0, 10));
    reject(data + "!");
    fs::remove(path);
    CHECK(fs::remove(dir));
}

int main() {
    TekkenTokenizer tok;
    init(tok);
    Mistral5ChatEncoder chat(tok);
    turns(tok, chat);
    images(tok, chat);
    persistence();
    auto order = cp::plan_eviction_order({{1,1,1,true}, {2,2,2}, {3,3,1},
                                           {4,4,0}, {5,5,1}, {6,6,0}}, 3);
    CHECK(order.front().node_id == 3 && order[1].tier == cp::EvictionTier::BranchFork);
    for (int i = 2; i < 5; ++i) CHECK(order[i].tier == cp::EvictionTier::RecentTurn);
    CHECK(order.back().tier == cp::EvictionTier::Root);
    std::set<std::string> keys;
    for (const auto& spec : hf::settings::registry()) {
        if (!keys.insert(spec.name).second) throw std::runtime_error("duplicate setting");
        if (std::string_view(spec.name) == "NEFON_PREFIX_PROTECT_RECENT")
            CHECK(std::string_view(spec.default_value) == "3");
        if (std::string_view(spec.name) == "NEFON_REASONING_RESTORE_PATH")
            CHECK(std::string_view(spec.default_value).empty());
    }
    CHECK(keys.count("NEFON_PREFIX_PROTECT_RECENT") && keys.count("NEFON_REASONING_RESTORE_PATH"));
    std::cout << "W105 PASS " << passed << " checks, " << keys.size() << " unique settings\n";
}
