#include "dsv41_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace hf::dsv41;

int main(int argc, char** argv) {
    std::string model_dir = "/home/aisever/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
    int gen_len = 64;
    int max_seq = 16384;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = std::atoi(argv[++i]);
    }

    Dsv41Engine engine;
    Dsv41EngineOptions opt;
    opt.max_seq_len = max_seq;
    opt.prefill_chunk = 2048;
    opt.attn_tile_t = 512;
    opt.moe_slice_t = 1024;
    opt.enable_dspark = true;
    opt.dspark_conf_threshold = 0.40f;
    opt.verbose = true;

    engine.init(model_dir, opt);

    const std::string prompt_text = "<｜begin▁of▁sentence｜>The capital of France is";
    auto prompt_ids = engine.tokenizer().encode(prompt_text, false);
    if (prompt_ids.empty() || prompt_ids[0] != 0) prompt_ids.insert(prompt_ids.begin(), 0);
    std::printf("Prompt (%zu tokens):", prompt_ids.size());
    for (int32_t id : prompt_ids) std::printf(" %d", id);
    std::printf("\n");

    int failures = 0;
    auto check = [&](bool ok, const std::string& msg) {
        if (ok) {
            std::printf("  [ok]   %s\n", msg.c_str());
        } else {
            std::printf("  [FAIL] %s\n", msg.c_str());
            ++failures;
        }
    };


    if (std::getenv("NEFON_DSV41_PROF_DECODE")) {
        engine.reset();
        std::vector<float> lg;
        engine.prefill_prompt(prompt_ids.data(), (int)prompt_ids.size(), lg, false);
        int32_t tok = 11111;
        // Warm 2 tokens
        for (int i = 0; i < 2; ++i) engine.forward_trunk(&tok, 1, false, &lg, -1, true);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) engine.forward_trunk(&tok, 1, false, &lg, -1, true);
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int32_t> dt; std::vector<float> dc;
        engine.dspark_seed(engine.kv_state().pos - 1, 1, 0);
        auto d0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) engine.dspark_draft(tok, engine.kv_state().pos, dt, dc);
        auto d1 = std::chrono::steady_clock::now();
        // Verify batch T=5
        std::vector<int32_t> b5 = {tok, 100, 101, 102, 103};
        engine.prefill_prompt(prompt_ids.data(), (int)prompt_ids.size(), lg, false); // wait doesn't reset!
        engine.reset();
        engine.prefill_prompt(prompt_ids.data(), (int)prompt_ids.size(), lg, false);
        auto v0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) engine.forward_trunk(b5.data(), 5, true, &lg, -1, true);
        auto v1 = std::chrono::steady_clock::now();
        std::printf("[PROF] T=1 trunk+head: %.2f ms/step | DSpark draft(5): %.2f ms/step | T=5 verify: %.2f ms/step\n",
            std::chrono::duration<double, std::milli>(t1-t0).count() / 20.0,
            std::chrono::duration<double, std::milli>(d1-d0).count() / 20.0,
            std::chrono::duration<double, std::milli>(v1-v0).count() / 10.0);
        return 0;
    }

    // 1. Exact greedy baseline (16 tokens, no DSpark)
    Dsv41GenParams p_base;
    p_base.max_tokens = 16;
    p_base.temperature = 0.0f;
    p_base.use_dspark = false;
    auto r_base = engine.generate(prompt_ids, p_base);
    check(!r_base.gen_ids.empty() && r_base.gen_ids[0] == 11111,
          "First token matches ref.py (11111 ' Paris'): got=" +
          std::to_string(r_base.gen_ids.empty() ? -1 : r_base.gen_ids[0]));

    const double base_tps = (r_base.gen_ids.size() > 1 && r_base.decode_ms > 0)
        ? (static_cast<double>(r_base.gen_ids.size() - 1) * 1000.0 / r_base.decode_ms) : 0.0;
    std::printf("  Baseline no-DSpark: %zu tokens in %.1f ms (%.2f tok/s) | text: %s\n",
                r_base.gen_ids.size(), r_base.decode_ms, base_tps,
                engine.tokenizer().decode(r_base.gen_ids, false).c_str());

    // 2. Greedy with DSpark speculative decoding (must be 100% identical to baseline!)
    Dsv41GenParams p_spec;
    p_spec.max_tokens = 16;
    p_spec.temperature = 0.0f;
    p_spec.use_dspark = true;
    auto r_spec = engine.generate(prompt_ids, p_spec);
    bool exact_match = (r_base.gen_ids == r_spec.gen_ids);
    if (!exact_match) {
        std::printf("  Base ids:");
        for (int32_t x : r_base.gen_ids) std::printf(" %d", x);
        std::printf("\n  Spec ids:");
        for (int32_t x : r_spec.gen_ids) std::printf(" %d", x);
        std::printf("\n");
    }
    check(exact_match, "DSpark greedy 16 tokens matches exact trunk baseline bit-for-bit");

    // 3. Sustained decode benchmark on realistic coding prompt (`gen_len` tokens)
    const std::string bench_prompt = engine.tokenizer().format_chat({
        {"user", "Write a fast C++20 thread-safe LRU cache with O(1) get and put methods, clean modular helpers, and brief complexity analysis."}
    }, true, false);
    auto bench_ids = engine.tokenizer().encode(bench_prompt, false);
    Dsv41GenParams p_bench;
    p_bench.max_tokens = gen_len;
    p_bench.temperature = 0.0f;
    p_bench.use_dspark = true;
    // Run once to warm LRU + verify steady-state decode speed
    auto r_warm = engine.generate(bench_ids, p_bench);
    auto r_bench = engine.generate(bench_ids, p_bench);
    const double spec_tps = (r_bench.gen_ids.size() > 1 && r_bench.decode_ms > 0)
        ? (static_cast<double>(r_bench.gen_ids.size() - 1) * 1000.0 / r_bench.decode_ms) : 0.0;
    const double mean_acc = (r_bench.spec_steps > 0)
        ? (static_cast<double>(r_bench.spec_accepted) / r_bench.spec_steps) : 0.0;
    const double acc_rate = (r_bench.spec_drafted > 0)
        ? (100.0 * r_bench.spec_accepted / r_bench.spec_drafted) : 0.0;
    std::printf("  Warm DSpark run: gen=%zu, steps=%d, drafted=%d, accepted=%d (%.1f%%, avg +%.2f/step), decode=%.1f ms (%.2f tok/s)\n",
                r_bench.gen_ids.size(), r_bench.spec_steps, r_bench.spec_drafted, r_bench.spec_accepted,
                acc_rate, mean_acc, r_bench.decode_ms, spec_tps);
    std::printf("  Warmup run: %.2f tok/s | Output sample: %.160s\n",
                (r_warm.gen_ids.size() > 1 && r_warm.decode_ms > 0)
                    ? (static_cast<double>(r_warm.gen_ids.size() - 1) * 1000.0 / r_warm.decode_ms) : 0.0,
                engine.tokenizer().decode(r_bench.gen_ids, true).c_str());

    uint64_t vh = 0, lh = 0, cm = 0;
    engine.get_moe_stats(vh, lh, cm);
    const uint64_t tot_exp = vh + lh + cm;
    std::printf("  MoE Stats (cum): static_vram=%llu (%.1f%%), lru_hit=%llu (%.1f%%), cold_miss=%llu (%.1f%%)\n",
                (unsigned long long)vh, tot_exp ? 100.0 * vh / tot_exp : 0.0,
                (unsigned long long)lh, tot_exp ? 100.0 * lh / tot_exp : 0.0,
                (unsigned long long)cm, tot_exp ? 100.0 * cm / tot_exp : 0.0);
    std::printf("Summary: %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
