#include "live_session_monitor.hpp"
#include "living_core_api.hpp"
#include "nemochonk_deltaseam_service.hpp"
#include "settings_registry.hpp"
#include "web_ui.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void write_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(ofs), "open temp file for write");
    ofs << content;
}

static void test_live_session_monitor() {
    using hf::LiveSessionMonitor;

    // 1. Client detection
    check(LiveSessionMonitor::detect_client_name("pi-coding", "", "/v1/messages") == "pi", "detect pi via header");
    check(LiveSessionMonitor::detect_client_name("", "claude-code/1.2.3", "/v1/messages") == "claude-code", "detect claude-code via UA");
    check(LiveSessionMonitor::detect_client_name("", "Cursor/0.45", "/v1/chat/completions") == "cursor", "detect cursor");
    check(LiveSessionMonitor::detect_client_name("megaslot-chat", "", "/v1/chat/completions") == "megaslot-chat", "detect megaslot-chat");
    check(LiveSessionMonitor::detect_client_name("", "", "/v1/messages") == "anthropic-api", "fallback anthropic-api");
    check(LiveSessionMonitor::detect_client_name("", "", "/v1/chat/completions") == "openai-api", "fallback openai-api");

    // 2. Full lifecycle + streaming batch + tool calls
    LiveSessionMonitor mon;
    mon.set_capture_text(true);

    LiveSessionMonitor::BeginTurnInfo info;
    info.req_id = 42;
    info.client = "pi";
    info.endpoint = "/v1/messages";
    info.model = "nemochonk-nano-95b";
    info.effort = "high";
    info.active_lora = "slot1-dt-v4";
    info.prompt_preview = "Fix evict_planner.hpp watermark";
    info.incoming_tools = {{"read_file", 2, 1200}};
    info.prompt_tokens = 20000;
    info.is_linear_followup = true;
    info.starts_in_think = true;

    const uint64_t s1 = mon.begin_turn(info);
    check(s1 == 1, "first turn seq == 1");
    mon.mark_prefill_done(s1, 19500, 120.0, true);

    LiveSessionMonitor::StreamBatch batch(&mon, s1);
    for (int i = 0; i < 4; ++i) {
        batch.push("think ", "", 1, 0, false);
    }
    // Not forced and < 8 tokens -> might still be buffered until flush
    batch.flush();
    batch.push("", "answer text", 0, 2, true);
    mon.record_tool_call(s1, "edit_file", "{\"path\":\"a.cpp\"}");
    mon.finish_turn(s1, "tool_calls", 120.0, 250.0, 6, 4, 24, 18, 84.5);

    auto j = mon.to_json(0, 20006);
    check(j["latest_seq"] == 1, "latest_seq == 1");
    check(j["active"] == false, "turn done -> active false");
    check(j["current"]["client"] == "pi", "current client == pi");
    check(j["current"]["active_lora"] == "slot1-dt-v4", "active_lora preserved");
    check(j["current"]["prompt_preview"] == "Fix evict_planner.hpp watermark", "prompt preserved");
    check(j["current"]["tool_calls"].size() == 1, "tool_call recorded");
    check(j["current"]["incoming_tools"].size() == 1, "incoming_tools recorded");
    check(j["current"]["reasoning"] == "think think think think ", "reasoning accumulated");
    check(j["current"]["content"] == "answer text", "content accumulated");
    check(j["circuit_breakers"]["prefix_bust"]["status"] == "ok", "prefix_bust ok at 97.5% hit");
    check(j["circuit_breakers"]["ctx_rot"]["status"] == "ok", "ctx_rot ok at 20k");
    check(j["circuit_breakers"]["mtp_collapse"]["status"] == "ok", "mtp_collapse ok at 75%");
    check(j["circuit_breakers"]["loop_warn"]["status"] == "ok", "loop_warn ok");

    // 3. Circuit breaker: PREFIX_BUST warn & alert
    {
        LiveSessionMonitor cb_mon;
        LiveSessionMonitor::BeginTurnInfo bi;
        bi.prompt_tokens = 12000;
        bi.is_linear_followup = true;
        uint64_t sq = cb_mon.begin_turn(bi);
        cb_mon.mark_prefill_done(sq, 10000, 100.0); // 83.3% hit -> warn
        auto jw = cb_mon.to_json(0, 12000);
        check(jw["circuit_breakers"]["prefix_bust"]["status"] == "warn", "prefix_bust warn <95%");

        cb_mon.mark_prefill_done(sq, 0, 100.0);
        bi.prompt_tokens = 40000;
        uint64_t sq2 = cb_mon.begin_turn(bi);
        cb_mon.mark_prefill_done(sq2, 4000, 100.0); // uncached 36000 > 32768 -> alert
        auto ja = cb_mon.to_json(0, 40000);
        check(ja["circuit_breakers"]["prefix_bust"]["status"] == "alert", "prefix_bust alert >32768 uncached");
    }

    // 4. Circuit breaker: CTX_ROT warn & alert
    {
        auto jw = mon.to_json(0, 65536);
        check(jw["circuit_breakers"]["ctx_rot"]["status"] == "warn", "ctx_rot warn >= 65536");
        auto ja = mon.to_json(0, 81920);
        check(ja["circuit_breakers"]["ctx_rot"]["status"] == "alert", "ctx_rot alert >= 81920");
    }

    // 5. Circuit breaker: MTP_COLLAPSE warn & alert
    {
        LiveSessionMonitor m2;
        LiveSessionMonitor::BeginTurnInfo bi;
        bi.prompt_tokens = 500;
        uint64_t sq = m2.begin_turn(bi);
        m2.finish_turn(sq, "stop", 10.0, 50.0, 20, 0, 20, 8); // 40% -> warn
        check(m2.to_json(0, 520)["circuit_breakers"]["mtp_collapse"]["status"] == "warn", "mtp_collapse warn <45%");
        uint64_t sq2 = m2.begin_turn(bi);
        m2.finish_turn(sq2, "stop", 10.0, 50.0, 20, 0, 20, 5); // 25% -> alert
        check(m2.to_json(0, 520)["circuit_breakers"]["mtp_collapse"]["status"] == "alert", "mtp_collapse alert <32%");
        uint64_t sq3 = m2.begin_turn(bi);
        m2.finish_turn(sq3, "stop", 10.0, 50.0, 20, 0, 10, 1); // <16 verified -> ok
        check(m2.to_json(0, 520)["circuit_breakers"]["mtp_collapse"]["status"] == "ok", "mtp_collapse ok <16 verified");
    }

    // 6. Circuit breaker: LOOP_WARN (length + unclosed think + repetition)
    {
        LiveSessionMonitor m3;
        LiveSessionMonitor::BeginTurnInfo bi;
        bi.starts_in_think = true;
        uint64_t sq = m3.begin_turn(bi);
        m3.finish_turn(sq, "length", 10.0, 50.0, 50, 10, 0, 0);
        check(m3.to_json(0, 100)["circuit_breakers"]["loop_warn"]["status"] == "warn", "loop_warn length");

        uint64_t sq2 = m3.begin_turn(bi);
        m3.append_stream_delta(sq2, "still thinking...", "", 5000, 0);
        check(m3.to_json(0, 5000)["circuit_breakers"]["loop_warn"]["status"] == "warn", "loop_warn unclosed think");
        m3.finish_turn(sq2, "stop", 10.0, 50.0, 5000, 5000, 0, 0);

        std::string rep;
        for (int i = 0; i < 8; ++i) rep += "Repeating the exact same sentence over and over again!\n";
        uint64_t sq3 = m3.begin_turn(bi);
        m3.finish_turn(sq3, "stop", 10.0, 50.0, 100, 0, 0, 0, 0.0, "", rep);
        check(m3.to_json(0, 100)["circuit_breakers"]["loop_warn"]["status"] == "alert", "loop_warn repetition alert");
    }

    // 7. Ring buffer cap & text cap & since_seq
    for (int i = 0; i < 24; ++i) {
        LiveSessionMonitor::BeginTurnInfo bi;
        bi.prompt_tokens = static_cast<size_t>(100 + i);
        std::string big(20000, 'x');
        bi.prompt_preview = big;
        uint64_t sq = mon.begin_turn(bi);
        mon.finish_turn(sq, "stop", 5.0, 10.0, 4, 0, 0, 0);
    }
    auto jcap = mon.to_json(0, 500);
    check(jcap["turns"].size() == LiveSessionMonitor::kMaxTurns, "turns ring capped at 16");
    check(jcap["router_trace"].size() <= LiveSessionMonitor::kMaxTrace, "router_trace ring capped at 48");
    check(jcap["current"]["prompt_preview"].get<std::string>().size() <= LiveSessionMonitor::kMaxTextBytes, "prompt text capped at 16 KiB");
    auto jsince = mon.to_json(24, 500);
    check(jsince["turns"].size() == 1 && jsince["turns"][0]["seq"] == 25, "since_seq filters old turns");

    // 8. Privacy-off stripping
    {
        LiveSessionMonitor priv;
        priv.set_capture_text(false);
        LiveSessionMonitor::BeginTurnInfo bi;
        bi.prompt_preview = "SECRET PROMPT";
        bi.incoming_tools = {{"read_secret", 1, 999}};
        bi.prompt_tokens = 123;
        uint64_t sq = priv.begin_turn(bi);
        priv.append_stream_delta(sq, "SECRET THINK", "SECRET ANSWER", 5, 7);
        priv.record_tool_call(sq, "run_cmd", "SECRET ARGS");
        priv.finish_turn(sq, "stop", 10.0, 20.0, 12, 5, 10, 8, 50.0, "SECRET R", "SECRET C");
        auto jp = priv.to_json(0, 135);
        check(jp["capture_text"] == false, "capture_text flag false");
        check(jp["current"]["prompt_preview"] == "", "privacy strips prompt");
        check(jp["current"]["reasoning"] == "", "privacy strips reasoning");
        check(jp["current"]["content"] == "", "privacy strips content");
        check(jp["current"]["tool_calls"][0]["args_preview"] == "", "privacy strips tool args");
        check(jp["current"]["prompt_tokens"] == 123, "privacy keeps numeric prompt_tokens");
        check(jp["current"]["reasoning_tokens"] == 5, "privacy keeps numeric reasoning_tokens");
        check(jp["current"]["answer_tokens"] == 7, "privacy keeps numeric answer_tokens");
    }

    // 9. Incoming tool extraction (OpenAI + Anthropic)
    nlohmann::json msgs = nlohmann::json::array({
        {{"role", "assistant"}, {"tool_calls", {{{"id", "c1"}, {"function", {{"name", "grep_search"}, {"arguments", "{}"}}}}}}},
        {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "hit1\nhit2"}},
        {{"role", "user"}, {"content", {{{"type", "text"}, {"text", "hi"}}}}}
    });
    auto inc = LiveSessionMonitor::extract_incoming_tools(msgs);
    check(inc.size() == 1 && inc[0].name == "grep_search" && inc[0].count == 1, "extract_incoming_tools OpenAI");

    // 10. Real-time live prefill speed / progress % / ETA & live spec_accept_pct during decode
    {
        LiveSessionMonitor lm;
        LiveSessionMonitor::BeginTurnInfo bi;
        bi.client = "pi";
        bi.endpoint = "/v1/messages";
        bi.prompt_tokens = 250000;
        const uint64_t sq = lm.begin_turn(bi);
        const int64_t start_10s_ago = LiveSessionMonitor::now_ms() - 10000;
        lm.mark_prefill_base(sq, 50000, start_10s_ago); // 200K remaining to prefill
        auto jp = lm.to_json(0, 100000); // 50K done out of 200K in ~10s -> ~5000 tok/s, 25%, ~30s ETA
        const auto& cur = jp["current"];
        check(cur["phase"] == "prefill", "live prefill phase == prefill");
        check(cur["prefill_base_pos"] == 50000, "prefill_base_pos == 50000");
        check(cur["prefill_total_toks"] == 200000, "prefill_total_toks == 200000");
        check(cur["prefill_done_toks"] == 50000, "prefill_done_toks == 50000");
        check(cur["prefill_pct"].get<double>() >= 24.9 && cur["prefill_pct"].get<double>() <= 25.1, "prefill_pct ~25%");
        check(cur["live_prefill_tps"].get<double>() > 1000.0, "live_prefill_tps > 1000 tok/s");
        check(cur["prefill_eta_s"].get<double>() > 10.0, "prefill_eta_s positive");

        // Live spec_accept_pct update via append_stream_delta and StreamBatch::push_spec
        lm.mark_prefill_done(sq, 50000, 40000.0, true);
        lm.append_stream_delta(sq, "think", "", 2, 0, /*n_spec_verified=*/10, /*n_spec_accepted=*/7);
        auto jd1 = lm.to_json(0, 250002);
        check(jd1["current"]["spec_verified"] == 10 && jd1["current"]["spec_accepted"] == 7, "live spec counts recorded");
        check(jd1["current"]["spec_accept_pct"].get<double>() >= 69.9 && jd1["current"]["spec_accept_pct"].get<double>() <= 70.1,
              "live spec_accept_pct ~70%");

        LiveSessionMonitor::StreamBatch sb(&lm, sq);
        sb.push_spec(10, 9, /*force=*/true);
        auto jd2 = lm.to_json(0, 250011);
        check(jd2["current"]["spec_verified"] == 20 && jd2["current"]["spec_accepted"] == 16, "StreamBatch::push_spec accumulated");
        check(jd2["current"]["spec_accept_pct"].get<double>() >= 79.9 && jd2["current"]["spec_accept_pct"].get<double>() <= 80.1,
              "StreamBatch::push_spec updated spec_accept_pct ~80%");

        // LiveTelemetry::active_json live prefill check
        hf::LiveTelemetry tel;
        tel.begin_prefill(7, true, 100000);
        tel.set_prefill_base(20000, 100000, hf::LiveTelemetry::now_ms() - 4000); // 80K remaining, 4s elapsed
        auto act = tel.active_json(40000); // 20K done -> 25%, ~5000 tok/s, ~12s ETA
        check(act["phase"] == "prefill", "LiveTelemetry active phase == prefill");
        check(act["prefill_done_toks"] == 20000, "LiveTelemetry prefill_done_toks == 20000");
        check(act["prefill_pct"].get<double>() >= 24.9 && act["prefill_pct"].get<double>() <= 25.1, "LiveTelemetry prefill_pct ~25%");
        check(act["live_prefill_tps"].get<double>() > 1000.0, "LiveTelemetry live_prefill_tps > 1000");
        check(act["prefill_eta_s"].get<double>() > 5.0, "LiveTelemetry prefill_eta_s > 5s");
    }

    std::printf("PASS: test_live_session_monitor\n");
}

static void test_living_core_api() {
    const fs::path tmp_root = fs::temp_directory_path() / "megaslot_ui_api_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    const fs::path lc_dir = tmp_root / "living_core";
    const fs::path mc_dir = tmp_root / "memcards";

    // 1. Missing directory graceful fallback
    hf::LivingCoreApi api_empty(lc_dir.string(), false);
    hf::LivingCoreEngineSnapshot snap;
    snap.model_id = "test-95b";
    snap.vram_used_mib = 20480.0;
    snap.vram_total_mib = 24576.0;
    snap.context_seq_len = 4096;
    snap.max_context = 262144;
    snap.prefix_live_slots = 12;
    snap.prefix_max_slots = 64;
    snap.active_lora = "dt_v4";
    snap.runtime_loras = {"dt_v4", "sw_v2"};

    auto st0 = api_empty.build_status_json(snap);
    check(st0["ok"] == true, "missing dir status ok");
    check(st0["files_present"]["training_live_status"] == false, "missing training file flagged false");
    check(st0["files_present"]["memcard_status"] == false, "missing memcard file flagged false");
    check(st0["engine"]["model_id"] == "test-95b", "engine model_id merged");
    check(st0["engine"]["active_lora"] == "dt_v4", "engine active_lora merged");

    // 2. Full JSON aggregation + malformed file resilience
    write_file(lc_dir / "training_live_status.json", R"({"backend":"local_rx7900xtx","step":12,"loss":0.42})");
    write_file(lc_dir / "staging_status.json", R"({"gold_episodes":888})");
    write_file(lc_dir / "canary_report.json", R"({"passed":64,"total":64,"status":"pass"})");
    write_file(lc_dir / "cycle_history.json", R"([{"cycle":1,"status":"ok"}])");
    write_file(mc_dir / "memcard_status.json", R"({"cards":[{"name":"dev-docs","status":"HIT"}]})");
    auto st1 = api_empty.build_status_json(snap);
    check(st1["files_present"]["training_live_status"] == true, "training present");
    check(st1["files_present"]["staging_status"] == true, "staging present");
    check(st1["files_present"]["canary_report"] == true, "canary present");
    check(st1["files_present"]["cycle_history"] == true, "history present");
    check(st1["files_present"]["memcard_status"] == true, "memcard present");
    check(st1["staging_status"]["gold_episodes"] == 888, "staging parsed");
    check(st1["memcard_status"]["cards"][0]["name"] == "dev-docs", "memcard parsed");

    // Malformed JSON should not crash
    write_file(lc_dir / "canary_report.json", "{broken json");
    auto st_bad = api_empty.build_status_json(snap);
    check(st_bad["files_present"]["canary_report"] == false, "malformed canary treated as missing");

    // 3. All 5 whitelisted atomic actions
    auto r1 = api_empty.handle_action_raw("harvest", R"({"action":"start","max_minutes":90,"only_when_idle":true})");
    check(r1.http_status == 200 && r1.body["queued"] == true, "harvest queued");
    auto r2 = api_empty.handle_action_raw("train-start", R"({"backend":"colab_g4","job_type":"slot1_dt","max_cu_cap":40,"auto_stop_on_finish":true,"auto_import_canary":true})");
    check(r2.http_status == 200 && r2.body["queued"] == true, "train-start queued");
    auto r3 = api_empty.handle_action_raw("remote-stop", R"({"provider":"ssh_remote"})");
    check(r3.http_status == 200 && r3.body["queued"] == true, "remote-stop queued");
    auto r4 = api_empty.handle_action_raw("prepare-bundle", R"({"target":"local"})");
    check(r4.http_status == 200 && r4.body["queued"] == true, "prepare-bundle queued");
    auto r5 = api_empty.handle_action_raw("rollback", R"({"slot":1,"target_version":"v3"})");
    check(r5.http_status == 200 && r5.body["queued"] == true, "rollback queued");
    check(fs::exists(lc_dir / "pending_action.json"), "pending_action.json exists");

    auto st2 = api_empty.build_status_json(snap);
    check(st2["files_present"]["pending_action"] == true, "pending_action present in status");
    check(st2["pending_action"]["action"] == "rollback", "last pending_action is rollback");

    // 4. Readonly guard returns HTTP 403
    hf::LivingCoreApi api_ro(lc_dir.string(), true);
    check(api_ro.handle_action_raw("harvest", R"({"action":"start"})").http_status == 403, "ro blocks harvest");
    check(api_ro.handle_action_raw("train-start", R"({"backend":"local_rx7900xtx","job_type":"dt"})").http_status == 403, "ro blocks train-start");
    check(api_ro.handle_action_raw("remote-stop", R"({"provider":"colab_g4"})").http_status == 403, "ro blocks remote-stop");
    check(api_ro.handle_action_raw("prepare-bundle", R"({"target":"remote"})").http_status == 403, "ro blocks prepare-bundle");
    check(api_ro.handle_action_raw("rollback", R"({"slot":1,"target_version":"v3"})").http_status == 403, "ro blocks rollback");

    // 5. Validation & path traversal rejection (HTTP 400)
    check(api_empty.handle_action_raw("harvest", R"({"action":"rm_rf"})").http_status == 400, "invalid harvest action");
    check(api_empty.handle_action_raw("harvest", R"({"action":"start","max_minutes":999})").http_status == 400, "max_minutes > 240");
    check(api_empty.handle_action_raw("train-start", R"({"backend":"aws","job_type":"x"})").http_status == 400, "invalid backend");
    check(api_empty.handle_action_raw("train-start", R"({"backend":"colab_g4","job_type":"../evil"})").http_status == 400, "job_type traversal");
    check(api_empty.handle_action_raw("remote-stop", R"({"provider":"evil"})").http_status == 400, "invalid provider");
    check(api_empty.handle_action_raw("prepare-bundle", R"({"target":"cloud"})").http_status == 400, "invalid target");
    check(api_empty.handle_action_raw("rollback", R"({"slot":3,"target_version":"v3"})").http_status == 400, "invalid slot");
    check(api_empty.handle_action_raw("rollback", R"({"slot":1,"target_version":"../../etc/passwd"})").http_status == 400, "rollback path traversal");
    check(api_empty.handle_action_raw("harvest", "{invalid").http_status == 400, "invalid json");

    fs::remove_all(tmp_root, ec);
    std::printf("PASS: test_living_core_api\n");
}

static void test_settings_registry_flags() {
    auto rep = hf::settings::validate({
        "MEGASLOT_UI_LIVE_MONITOR=0",
        "MEGASLOT_LIVING_CORE_DIR=/tmp/lc",
        "MEGASLOT_LIVING_CORE_READONLY=1",
        "MEGASLOT_DSA_PAGE_BALSA64=1",
        "MEGASLOT_GDP_WY_SHADOW=1",
        "MEGASLOT_GDP_CDER_MODE=1",
        "MEGASLOT_LORA_FUSED_CLAMPED_RELU2=1",
        "MEGASLOT_LORA_VEC4=1",
        "MEGASLOT_MOE_SHEXP_PARALLEL_DAG=1",
        "MEGASLOT_DELTA_SEAM_INJECT=1",
        "MEGASLOT_MCARD_ISOLATED_HEAP=1",
        "MEGASLOT_DELTA_SEAM_DIR=/tmp/deltaseam"
    });
    check(rep.ok(), "new settings validate cleanly");
    check(rep.unknown.empty(), "new settings recognized (zero unknown)");
    check(rep.value_of("NEFON_LIVING_CORE_DIR") == "/tmp/lc", "MEGASLOT_LIVING_CORE_DIR mapped");
    check(rep.is_active("NEFON_LIVING_CORE_READONLY"), "MEGASLOT_LIVING_CORE_READONLY active");
    check(rep.is_active("NEFON_DSA_PAGE_BALSA64"), "MEGASLOT_DSA_PAGE_BALSA64 active");
    check(rep.is_active("NEFON_GDP_WY_SHADOW"), "MEFON_GDP_WY_SHADOW active");
    check(rep.value_of("NEFON_GDP_CDER_MODE") == "1", "MEFON_GDP_CDER_MODE mapped");
    check(rep.is_active("NEFON_LORA_FUSED_CLAMPED_RELU2"), "MEFON_LORA_FUSED_CLAMPED_RELU2 active");
    check(rep.is_active("NEFON_LORA_VEC4"), "MEFON_LORA_VEC4 active");
    check(rep.is_active("NEFON_MOE_SHEXP_PARALLEL_DAG"), "MEFON_MOE_SHEXP_PARALLEL_DAG active");
    check(rep.is_active("NEFON_DELTA_SEAM_INJECT"), "MEFON_DELTA_SEAM_INJECT active");
    check(rep.is_active("NEFON_MCARD_ISOLATED_HEAP"), "MEFON_MCARD_ISOLATED_HEAP active");
    check(rep.value_of("NEFON_DELTA_SEAM_DIR") == "/tmp/deltaseam", "MEFON_DELTA_SEAM_DIR mapped");
    std::printf("PASS: test_settings_registry_flags\n");
}

static void test_deltaseam_http_adapters() {
    namespace ds_svc = hf::nemochonk::deltaseam_service;

    // 1. Zero-regression noop when env flags are 0 (default)
    {
        ds_svc::DeltaSeamServiceConfig off_cfg;
        off_cfg.delta_seam_enabled = false;
        off_cfg.mcard_enabled = false;
        ds_svc::DeltaSeamService svc_off(off_cfg);

        auto r_inj = ds_svc::handle_deltaseam_inject_json(svc_off, R"({"session_id":"s0"})");
        check(r_inj.http_status == 200 && r_inj.body["ok"] == true && r_inj.body["noop_bypass"] == true,
              "inject noop bypass when disabled");

        auto r_att = ds_svc::handle_mcard_attach_json(svc_off, R"({"session_id":"s0","card_id":"c1"})");
        check(r_att.http_status == 200 && r_att.body["ok"] == true && r_att.body["noop_bypass"] == true,
              "attach noop bypass when disabled");

        auto r_st = ds_svc::handle_deltaseam_status_json(svc_off, "");
        check(r_st.http_status == 200 && r_st.body["noop_bypass"] == true &&
              r_st.body["vram_bytes_added"] == 0,
              "status reports noop bypass and 0 VRAM");
    }

    // 2. Malformed JSON & empty body -> 400
    {
        ds_svc::DeltaSeamServiceConfig cfg;
        cfg.delta_seam_enabled = true;
        cfg.mcard_enabled = true;
        ds_svc::DeltaSeamService svc(cfg);

        check(ds_svc::handle_deltaseam_inject_json(svc, "{bad").http_status == 400, "inject malformed json -> 400");
        check(ds_svc::handle_deltaseam_inject_json(svc, "").http_status == 400, "inject empty body -> 400");
        check(ds_svc::handle_mcard_attach_json(svc, "{bad").http_status == 400, "attach malformed json -> 400");
        check(ds_svc::handle_mcard_detach_json(svc, "[]").http_status == 400, "detach non-object json -> 400");
        check(ds_svc::handle_deltaseam_status_json(svc, "../evil").http_status == 400, "status invalid session_id -> 400");

        // 3. Full inject -> attach -> status -> detach round-trip (Defect-D6 3x256=768, eta=2.0)
        const std::string sha(64, 'a');
        nlohmann::json inj_req = {
            {"session_id", "sess_rt"},
            {"corpus_doc_id", "doc1"},
            {"sha256", sha},
            {"block_32k_idx", 0},
            {"block_8k_idx", 0},
            {"byte_offset", 0},
            {"blob_taint", 3},
            {"seam_window_w", 32},
            {"last_4k_tail_tokens", 4096}
        };
        auto r_inj = ds_svc::handle_deltaseam_inject_json(svc, inj_req.dump());
        check(r_inj.http_status == 200 && r_inj.body["ok"] == true && r_inj.body["staged"] == true,
              "inject round-trip succeeded");

        nlohmann::json att1 = {
            {"session_id", "sess_rt"},
            {"card_id", "card1"},
            {"k_card", 256},
            {"anchor_count", 256},
            {"eta", 2.0},
            {"beta_topk", nlohmann::json::array({0.5, 1.0})},
            {"live_slot_ids", nlohmann::json::array({1, 2})},
            {"anchor_slot_ids", nlohmann::json::array({100, 101})}
        };
        auto r_att1 = ds_svc::handle_mcard_attach_json(svc, att1.dump());
        check(r_att1.http_status == 200 && r_att1.body["ok"] == true &&
              r_att1.body["plan"]["total_k_card"] == 256,
              "attach card1 round-trip succeeded");

        auto r_st = ds_svc::handle_deltaseam_status_json(svc, "sess_rt");
        check(r_st.http_status == 200 && r_st.body["session_found"] == true &&
              r_st.body["session"]["staged_blocks"] == 1 &&
              r_st.body["session"]["mcard_plan"]["active_cards"] == 1 &&
              r_st.body["session"]["mcard_plan"]["total_k_card"] == 256,
              "status round-trip reflects staged block and attached mcard");

        nlohmann::json det = {{"session_id", "sess_rt"}, {"card_id", "card1"}};
        auto r_det = ds_svc::handle_mcard_detach_json(svc, det.dump());
        check(r_det.http_status == 200 && r_det.body["ok"] == true && r_det.body["detached"] == 1,
              "detach round-trip succeeded");

        auto r_st2 = ds_svc::handle_deltaseam_status_json(svc, "sess_rt");
        check(r_st2.http_status == 200 && r_st2.body["session"]["mcard_plan"]["active_cards"] == 0 &&
              r_st2.body["session"]["mcard_plan"]["total_k_card"] == 0,
              "status after detach shows 0 active mcards");
    }

    std::printf("PASS: test_deltaseam_http_adapters\n");
}

static void test_web_ui_html() {
    const std::string_view html = hf::web_ui_html();
    check(!html.empty(), "web_ui_html non-empty");
    check(html.find("CONSOLE") != std::string_view::npos, "tab CONSOLE present");
    check(html.find("2ND MONITOR") != std::string_view::npos, "tab 2ND MONITOR present");
    check(html.find("LIVING CORE") != std::string_view::npos, "tab LIVING CORE present");
    check(html.find("SETTINGS") != std::string_view::npos, "tab SETTINGS present");
    check(html.find("STANDALONE LOCAL MODE") != std::string_view::npos, "local offline status text present");
    check(html.find("/api/live-session") != std::string_view::npos, "live-session endpoint wired");
    check(html.find("/api/decensor") != std::string_view::npos, "decensor endpoint wired");
    check(html.find("decensor-dip-row") != std::string_view::npos, "main-page decensor DIP switch present");
    check(html.find("slot0-opsdc-bar") != std::string_view::npos, "Slot 0 OPSDC bar present");
    check(html.find("MemCard V2.5") != std::string_view::npos, "MemCard V2.5 label present");
    check(html.find("Late-Blocks") != std::string_view::npos, "Late-Blocks-Only local preset present");
    check(html.find("CLAUDE_CODE_ATTRIBUTION_HEADER") != std::string_view::npos, "CLAUDE_CODE_ATTRIBUTION_HEADER in snippet");
    check(html.find("OFF (Unlim.)") != std::string_view::npos, "OFF (Unlim.) budget label present");
    check(html.find("SAME-ORIGIN") != std::string_view::npos, "honest SAME-ORIGIN CORS readout present");
    check(html.find("btn-scale-toggle") != std::string_view::npos, "UI scale topbar toggle present");
    check(html.find("applyUiScale") != std::string_view::npos, "applyUiScale present");
    check(html.find("PREFILLING") != std::string_view::npos, "PREFILLING indicator present");
    check(html.find("live_prefill_tps") != std::string_view::npos, "live_prefill_tps wired in UI");
    check(html.find("prefill_eta_s") != std::string_view::npos, "prefill_eta_s wired in UI");
    check(html.find("837 MiB") == std::string_view::npos, "no killed XL 837 MiB text");
    check(html.find("6 GiB") == std::string_view::npos, "no killed 6 GiB cartridge slab text");
    check(html.find("/v1/living-core/status") != std::string_view::npos, "living-core status wired");
    check(html.find("DEMO PREVIEW") != std::string_view::npos, "DEMO PREVIEW toggle present");
    check(html.find(")MS_UI_") == std::string_view::npos, "no raw-string delimiter leak");
    check(html.find("<script src=\"http") == std::string_view::npos, "no external script src");
    check(html.find("<link href=\"http") == std::string_view::npos, "no external stylesheet href");
    check(html.find("<link rel=\"stylesheet\" href=\"http") == std::string_view::npos, "no external css link");
    std::printf("PASS: test_web_ui_html (%zu bytes)\n", html.size());
}

int main() {
    test_live_session_monitor();
    test_living_core_api();
    test_settings_registry_flags();
    test_deltaseam_http_adapters();
    test_web_ui_html();
    std::printf("ALL megaslot_ui_api tests PASSED\n");
    return 0;
}
