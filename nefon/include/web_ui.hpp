#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <json.hpp>
#include "nemochonk_w120_sigusr1_backtrace.hpp" // Wave-120 B: lock-free request-telemetry mirror for the SIGUSR1 deadlock dump (pure C++20)

namespace hf {

// Per-context-bucket & global scalability statistics (medians p50, p10, p90, averages)
// across log-scale prompt-length buckets from 0 to 1M+ tokens.
// Bounded memory: keeps at most kMaxBucketSamples per bucket and kMaxGlobalSamples overall.
class ContextScaleStats {
public:
    static constexpr size_t kNumBuckets = 10;
    static constexpr size_t kMaxBucketSamples = 2048;
    static constexpr size_t kMaxGlobalSamples = 4096;

    struct BucketSpec {
        const char* label;
        size_t min_tokens;
        size_t max_tokens; // 0 = unbounded upper
    };

    static constexpr std::array<BucketSpec, kNumBuckets> kSpecs = {{
        {"0-4K",      0,       4096},
        {"4K-8K",     4096,    8192},
        {"8K-16K",    8192,    16384},
        {"16K-32K",   16384,   32768},
        {"32K-64K",   32768,   65536},
        {"64K-128K",  65536,   131072},
        {"128K-256K", 131072,  262144},
        {"256K-512K", 262144,  524288},
        {"512K-1M",   524288,  1048576},
        {"1M+",       1048576, 0}
    }};

    static size_t bucket_index(size_t in_tokens) noexcept {
        for (size_t i = 0; i + 1 < kNumBuckets; ++i) {
            if (in_tokens < kSpecs[i].max_tokens) return i;
        }
        return kNumBuckets - 1;
    }

    struct BucketData {
        uint64_t reqs = 0;
        uint64_t in_tokens = 0;
        uint64_t prefix_hit = 0;
        uint64_t new_prefill = 0;
        uint64_t out_tokens = 0;
        double prefill_ms_sum = 0.0;
        double decode_ms_sum = 0.0;
        std::deque<double> decode_tps;
        std::deque<double> prefill_tps;
        std::deque<double> prefill_tps_256plus;
        std::deque<double> prefill_ms;
    };

    void record(size_t in_tokens, size_t prefix_hit, size_t out_tokens,
                double prefill_ms, double decode_ms) {
        const size_t new_pre = (in_tokens > prefix_hit) ? (in_tokens - prefix_hit) : 0;
        const double pre_tps = (prefill_ms > 0.1 && new_pre > 0)
            ? (static_cast<double>(new_pre) * 1000.0 / prefill_ms) : 0.0;
        const double dec_tps = (decode_ms > 0.1 && out_tokens > 0)
            ? (static_cast<double>(out_tokens) * 1000.0 / decode_ms) : 0.0;

        auto push_ring = [](std::deque<double>& q, double v, size_t cap) {
            q.push_back(v);
            while (q.size() > cap) q.pop_front();
        };
        auto accum = [&](BucketData& b, size_t cap) {
            b.reqs += 1;
            b.in_tokens += in_tokens;
            b.prefix_hit += prefix_hit;
            b.new_prefill += new_pre;
            b.out_tokens += out_tokens;
            if (prefill_ms > 0.0) {
                b.prefill_ms_sum += prefill_ms;
                push_ring(b.prefill_ms, prefill_ms, cap);
            }
            if (decode_ms > 0.0) {
                b.decode_ms_sum += decode_ms;
            }
            if (dec_tps > 0.0) push_ring(b.decode_tps, dec_tps, cap);
            if (pre_tps > 0.0) {
                push_ring(b.prefill_tps, pre_tps, cap);
                if (new_pre >= 256) push_ring(b.prefill_tps_256plus, pre_tps, cap);
            }
        };

        accum(global_, kMaxGlobalSamples);
        accum(buckets_[bucket_index(in_tokens)], kMaxBucketSamples);
    }

    nlohmann::json medians_json() const {
        return format_bucket_(global_, nullptr);
    }

    nlohmann::json context_buckets_json() const {
        nlohmann::json arr = nlohmann::json::array();
        for (size_t i = 0; i < kNumBuckets; ++i) {
            if (buckets_[i].reqs == 0) continue;
            arr.push_back(format_bucket_(buckets_[i], &kSpecs[i]));
        }
        return arr;
    }

private:
    static double compute_quantile(const std::deque<double>& samples, double q) {
        if (samples.empty()) return 0.0;
        std::vector<double> v(samples.begin(), samples.end());
        std::sort(v.begin(), v.end());
        if (v.size() == 1) return v[0];
        const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        const double frac = pos - static_cast<double>(lo);
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    }

    static double round1(double x) noexcept { return std::round(x * 10.0) / 10.0; }

    static nlohmann::json format_bucket_(const BucketData& b, const BucketSpec* spec) {
        const double hit_pct = (b.in_tokens > 0)
            ? (100.0 * static_cast<double>(b.prefix_hit) / static_cast<double>(b.in_tokens)) : 0.0;
        const double dec_avg = (b.decode_ms_sum > 0.0 && b.out_tokens > 0)
            ? (static_cast<double>(b.out_tokens) * 1000.0 / b.decode_ms_sum) : 0.0;
        const double pre_avg = (b.prefill_ms_sum > 0.0 && b.new_prefill > 0)
            ? (static_cast<double>(b.new_prefill) * 1000.0 / b.prefill_ms_sum) : 0.0;
        nlohmann::json j = {
            {"reqs", b.reqs},
            {"in_tokens", b.in_tokens},
            {"prefix_hit_tokens", b.prefix_hit},
            {"new_prefill_tokens", b.new_prefill},
            {"out_tokens", b.out_tokens},
            {"hit_pct", round1(hit_pct)},
            {"avg_in_tokens", b.reqs > 0 ? (b.in_tokens / b.reqs) : 0},
            {"avg_out_tokens", b.reqs > 0 ? (b.out_tokens / b.reqs) : 0},
            {"decode_tps_p50", round1(compute_quantile(b.decode_tps, 0.50))},
            {"decode_tps_p10", round1(compute_quantile(b.decode_tps, 0.10))},
            {"decode_tps_p90", round1(compute_quantile(b.decode_tps, 0.90))},
            {"decode_tps_avg", round1(dec_avg)},
            {"prefill_tps_p50", round1(compute_quantile(b.prefill_tps, 0.50))},
            {"prefill_tps_p90", round1(compute_quantile(b.prefill_tps, 0.90))},
            {"prefill_tps_avg", round1(pre_avg)},
            {"prefill_tps_256plus_p50", round1(compute_quantile(b.prefill_tps_256plus, 0.50))},
            {"prefill_ms_p50", round1(compute_quantile(b.prefill_ms, 0.50))},
            {"prefill_ms_p90", round1(compute_quantile(b.prefill_ms, 0.90))}
        };
        if (spec != nullptr) {
            j["bucket"] = spec->label;
            j["min_tokens"] = spec->min_tokens;
            j["max_tokens"] = spec->max_tokens;
        }
        return j;
    }

    BucketData global_{};
    std::array<BucketData, kNumBuckets> buckets_{};
};

// Live in-flight request telemetry + recent request history ring buffer shared
// between both Qwen4 (OpenAiHttpServer) and Inkling-2-Mini (Inkling2HttpServer).
class LiveTelemetry {
public:
    static constexpr size_t kMaxHistory = 32;

    struct RequestRecord {
        uint64_t id = 0;
        int64_t ts_ms = 0;
        std::string api;           // "openai" | "anthropic"
        size_t in_tokens = 0;
        size_t prefix_hit = 0;
        size_t out_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int spec_steps = 0;
        int spec_accepted = 0;
        std::string finish_reason;
        bool stream = true;
    };

    struct ActiveGuard {
        LiveTelemetry& t;
        explicit ActiveGuard(LiveTelemetry& telemetry) : t(telemetry) {}
        ~ActiveGuard() { t.end_request(); }
        ActiveGuard(const ActiveGuard&) = delete;
        ActiveGuard& operator=(const ActiveGuard&) = delete;
    };

    LiveTelemetry() : server_start_ms_(now_ms()) {}

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    double uptime_seconds() const {
        int64_t diff = now_ms() - server_start_ms_;
        return diff > 0 ? (diff / 1000.0) : 0.0;
    }

    void begin_prefill(uint64_t req_id, bool is_anthropic, size_t prompt_tokens) {
        active_req_id_.store(req_id, std::memory_order_relaxed);
        active_api_.store(is_anthropic ? 1 : 0, std::memory_order_relaxed);
        active_prompt_tokens_.store(prompt_tokens, std::memory_order_relaxed);
        active_prefix_hit_.store(0, std::memory_order_relaxed);
        active_prefill_base_pos_.store(0, std::memory_order_relaxed);
        active_prefill_total_toks_.store(prompt_tokens, std::memory_order_relaxed);
        active_output_tokens_.store(0, std::memory_order_relaxed);
        active_reasoning_tokens_.store(0, std::memory_order_relaxed);
        active_start_ms_.store(now_ms(), std::memory_order_relaxed);
        active_first_token_ms_.store(0, std::memory_order_relaxed);
        active_phase_.store(1, std::memory_order_release);
        w120_mirror(1, 0, static_cast<uint32_t>(prompt_tokens)); // Wave-120 B: SIGUSR1 snapshot mirror
    }

    void set_prefill_base(size_t prefix_hit, size_t prompt_tokens, int64_t start_ms_override = 0) {
        const size_t hit = std::min(prefix_hit, prompt_tokens);
        active_prefix_hit_.store(hit, std::memory_order_relaxed);
        active_prefill_base_pos_.store(hit, std::memory_order_relaxed);
        active_prefill_total_toks_.store(prompt_tokens > hit ? (prompt_tokens - hit) : 0, std::memory_order_relaxed);
        active_start_ms_.store(start_ms_override > 0 ? start_ms_override : now_ms(), std::memory_order_relaxed);
    }

    void mark_prefill_done(size_t prefix_hit, size_t initial_out_tokens = 1) {
        active_prefix_hit_.store(prefix_hit, std::memory_order_relaxed);
        active_output_tokens_.store(initial_out_tokens, std::memory_order_relaxed);
        active_first_token_ms_.store(now_ms(), std::memory_order_relaxed);
        active_phase_.store(2, std::memory_order_release);
        w120_mirror(2, static_cast<uint32_t>(initial_out_tokens), 0xffffffffu); // Wave-120 B
    }

    void add_output_tokens(size_t n_tokens, size_t n_reasoning = 0) {
        if (n_tokens > 0) {
            active_output_tokens_.fetch_add(n_tokens, std::memory_order_relaxed);
        }
        if (n_reasoning > 0) {
            active_reasoning_tokens_.fetch_add(n_reasoning, std::memory_order_relaxed);
        }
        if (n_tokens > 0) { // Wave-120 B: mirror the absolute output-token count
            w120_mirror(-1, static_cast<uint32_t>(active_output_tokens_.load(std::memory_order_relaxed)), 0xffffffffu);
        }
    }

    void end_request() {
        active_phase_.store(0, std::memory_order_release);
        w120_mirror(0, 0xffffffffu, 0xffffffffu); // Wave-120 B
    }

    int active_phase() const noexcept {
        return active_phase_.load(std::memory_order_acquire);
    }

    // Wave-120 B: link the LiveTelemetry atomics to the SIGUSR1 compute-worker slot
    // (registered by run_generation_impl). -1 (default) => one relaxed load, nothing else.
    void set_w120_worker_slot(int slot) noexcept { w120_slot_.store(slot, std::memory_order_relaxed); }

    void record_history(RequestRecord rec) {
        if (rec.ts_ms == 0) rec.ts_ms = now_ms();
        std::lock_guard<std::mutex> lk(hist_mtx_);
        scale_stats_.record(rec.in_tokens, rec.prefix_hit, rec.out_tokens, rec.prefill_ms, rec.decode_ms);
        history_.push_front(std::move(rec));
        while (history_.size() > kMaxHistory) {
            history_.pop_back();
        }
    }

    nlohmann::json active_json(size_t current_seq_len = 0) const {
        const int phase = active_phase_.load(std::memory_order_acquire);
        const char* phase_str = (phase == 1) ? "prefill" : ((phase == 2) ? "decode" : "idle");
        const int64_t now = now_ms();
        const int64_t start = active_start_ms_.load(std::memory_order_relaxed);
        const int64_t first = active_first_token_ms_.load(std::memory_order_relaxed);
        const size_t prompt_toks = active_prompt_tokens_.load(std::memory_order_relaxed);
        const size_t prefix_hit = active_prefix_hit_.load(std::memory_order_relaxed);
        const size_t pre_base = active_prefill_base_pos_.load(std::memory_order_relaxed);
        const size_t pre_total = active_prefill_total_toks_.load(std::memory_order_relaxed);
        const size_t out_toks = active_output_tokens_.load(std::memory_order_relaxed);
        const double elapsed_ms = (phase > 0 && start > 0 && now >= start) ? double(now - start) : 0.0;
        size_t pre_done = 0;
        double pre_elapsed_s = 0.0;
        double live_pre_tps = 0.0;
        double pre_pct = 0.0;
        double pre_eta_s = 0.0;
        if (phase == 1) {
            pre_done = (current_seq_len > pre_base) ? std::min(current_seq_len - pre_base, pre_total) : 0;
            pre_elapsed_s = std::max(0.05, elapsed_ms / 1000.0);
            live_pre_tps = (pre_done > 0) ? (double(pre_done) / pre_elapsed_s) : 0.0;
            pre_pct = (pre_total > 0) ? std::min(100.0, (100.0 * double(pre_done)) / double(pre_total)) : 100.0;
            pre_eta_s = (live_pre_tps > 1.0 && pre_total > pre_done)
                ? (double(pre_total - pre_done) / live_pre_tps)
                : 0.0;
        } else if (phase == 2 && first >= start && start > 0) {
            pre_done = pre_total;
            pre_elapsed_s = double(first - start) / 1000.0;
            live_pre_tps = (pre_elapsed_s > 0.001 && pre_total > 0) ? (double(pre_total) / pre_elapsed_s) : 0.0;
            pre_pct = 100.0;
        }
        double live_tps = 0.0;
        if (phase == 2 && first > 0 && now > first && out_toks > 1) {
            live_tps = double(out_toks - 1) / (double(now - first) / 1000.0);
        }
        return {
            {"phase", phase_str},
            {"req_id", active_req_id_.load(std::memory_order_relaxed)},
            {"api", active_api_.load(std::memory_order_relaxed) == 1 ? "anthropic" : "openai"},
            {"prompt_tokens", prompt_toks},
            {"prefix_hit", prefix_hit},
            {"prefill_base_pos", pre_base},
            {"prefill_total_toks", pre_total},
            {"prefill_done_toks", pre_done},
            {"prefill_elapsed_s", std::round(pre_elapsed_s * 100.0) / 100.0},
            {"live_prefill_tps", std::round(live_pre_tps * 10.0) / 10.0},
            {"prefill_pct", std::round(pre_pct * 10.0) / 10.0},
            {"prefill_eta_s", std::round(pre_eta_s * 10.0) / 10.0},
            {"output_tokens", out_toks},
            {"reasoning_tokens", active_reasoning_tokens_.load(std::memory_order_relaxed)},
            {"elapsed_ms", std::round(elapsed_ms)},
            {"prefill_ms", (phase == 2 && first >= start) ? double(first - start) : (phase == 1 ? elapsed_ms : 0.0)},
            {"live_decode_tps", std::round(live_tps * 10.0) / 10.0}
        };
    }

    nlohmann::json recent_json() const {
        nlohmann::json arr = nlohmann::json::array();
        std::lock_guard<std::mutex> lk(hist_mtx_);
        for (const auto& r : history_) {
            const size_t new_prefill = (r.in_tokens > r.prefix_hit) ? (r.in_tokens - r.prefix_hit) : 0;
            const double prefill_tps = (r.prefill_ms > 1.0 && new_prefill > 0)
                ? (double(new_prefill) / (r.prefill_ms / 1000.0)) : 0.0;
            const double decode_tps = (r.decode_ms > 1.0 && r.out_tokens > 1)
                ? (double(r.out_tokens - 1) / (r.decode_ms / 1000.0)) : 0.0;
            const double spec_avg = (r.spec_steps > 0)
                ? (double(r.spec_accepted) / double(r.spec_steps)) : 0.0;
            arr.push_back({
                {"id", r.id},
                {"ts_ms", r.ts_ms},
                {"api", r.api},
                {"in_tokens", r.in_tokens},
                {"prefix_hit", r.prefix_hit},
                {"out_tokens", r.out_tokens},
                {"prefill_ms", std::round(r.prefill_ms * 10.0) / 10.0},
                {"decode_ms", std::round(r.decode_ms * 10.0) / 10.0},
                {"prefill_tps", std::round(prefill_tps * 10.0) / 10.0},
                {"decode_tps", std::round(decode_tps * 10.0) / 10.0},
                {"spec_steps", r.spec_steps},
                {"spec_accepted", r.spec_accepted},
                {"spec_avg", std::round(spec_avg * 100.0) / 100.0},
                {"finish_reason", r.finish_reason},
                {"stream", r.stream}
            });
        }
        return arr;
    }

    nlohmann::json medians_json() const {
        std::lock_guard<std::mutex> lk(hist_mtx_);
        return scale_stats_.medians_json();
    }

    nlohmann::json context_buckets_json() const {
        std::lock_guard<std::mutex> lk(hist_mtx_);
        return scale_stats_.context_buckets_json();
    }

private:
    int64_t server_start_ms_ = 0;
    std::atomic<int> active_phase_{0}; // 0=idle, 1=prefill, 2=decode
    // Wave-120 B: SIGUSR1 deadlock-dump mirror (lock-free; no-op unless a worker slot is linked).
    std::atomic<int> w120_slot_{-1};
    void w120_mirror(int phase, uint32_t out_tokens, uint32_t prompt_tokens) const noexcept {
        const int s = w120_slot_.load(std::memory_order_relaxed);
        if (s >= 0) hf::nemochonk::w120sig::update_compute_worker(s, phase, prompt_tokens, out_tokens);
    }
    std::atomic<uint64_t> active_req_id_{0};
    std::atomic<int> active_api_{0};
    std::atomic<size_t> active_prompt_tokens_{0};
    std::atomic<size_t> active_prefix_hit_{0};
    std::atomic<size_t> active_prefill_base_pos_{0};
    std::atomic<size_t> active_prefill_total_toks_{0};
    std::atomic<size_t> active_output_tokens_{0};
    std::atomic<size_t> active_reasoning_tokens_{0};
    std::atomic<int64_t> active_start_ms_{0};
    std::atomic<int64_t> active_first_token_ms_{0};

    mutable std::mutex hist_mtx_;
    std::deque<RequestRecord> history_;
    ContextScaleStats scale_stats_;
};

// Self-contained single-page Web UI (4-Tab MegaSlot SNES Studio Console v4,
// zero external dependencies, split into MSVC-safe raw string chunks < 45 KiB).
inline std::string_view web_ui_html() {
    static const std::string kHtml = []() {
        std::string s;
        s.reserve(192512);
        s += R"MS_UI_1(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MEGASLOT-95B — SNES Studio Console v4</title>
<style>
:root {
  --shell: #dfddd4;
  --shell-hi: #f2f0e8;
  --shell-mid: #c5c2b8;
  --shell-lo: #a8a498;
  --shell-dark: #747065;
  --well: #1d2026;
  --wood-bg: #583c28;
  --wood-plank: #6e4d34;
  --wood-hi: #876246;
  --wood-lo: #3c281a;
  --crt-bg: #15191e;
  --crt-panel: #1c222a;
  --crt-line: #2d3642;
  --crt-text: #e6ece9;
  --crt-muted: #94a59f;
  --sfc-blue: #2e5ea8;
  --sfc-red: #c63737;
  --sfc-green: #2b8a56;
  --sfc-amber: #d99a26;
  --led-g: #39d353;
  --led-a: #f2b43b;
  --led-b: #61a5ff;
  --led-r: #ef5350;
  --ink: #222326;
  --mono: 'Cascadia Mono', 'Cascadia Code', Consolas, monospace;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 100vw; height: 100vh; min-width: 1024px; min-height: 640px; overflow: hidden;
  background: var(--shell-mid);
  color: var(--ink);
  font-family: var(--mono);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
svg.px { shape-rendering: crispEdges; display: block; }
button, input, select { font-family: var(--mono); }
button { cursor: pointer; }
.crt-screen, .cockpit-crt, .composer, .chat-bar, .set-grid, input, select { color-scheme: dark; }
input[type="number"] { -moz-appearance: textfield; appearance: textfield; }
input[type="number"]::-webkit-outer-spin-button,
input[type="number"]::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }

.delta-svg {
  display: inline-block; vertical-align: -1px;
  width: 10px; height: 10px; flex-shrink: 0;
}

/* SNES Bevels */
.bevel-out {
  background: var(--shell);
  border-top: 2px solid var(--shell-hi);
  border-left: 2px solid var(--shell-hi);
  border-right: 2px solid var(--shell-dark);
  border-bottom: 2px solid var(--shell-dark);
  box-shadow: inset -1px -1px 0 var(--shell-lo), inset 1px 1px 0 #faf9f4;
}
.bevel-in {
  background: var(--well);
  border-top: 2px solid #0d0f12;
  border-left: 2px solid #0d0f12;
  border-right: 2px solid var(--shell-hi);
  border-bottom: 2px solid var(--shell-hi);
  box-shadow: inset 1px 1px 0 #050608;
}

/* App Shell */
.app {
  width: 100%; height: 100%;
  display: grid;
  grid-template-rows: 46px 1fr;
  gap: 8px;
  padding: 8px;
  background: repeating-linear-gradient(0deg, #b8b4a8 0px, #b8b4a8 2px, #bfbbb0 2px, #bfbbb0 4px);
}

/* LEDs */
.led {
  width: 7px; height: 7px; display: inline-block;
  border: 1px solid #0d0f12; background: #363a42; flex-shrink: 0;
}
.led.g { background: var(--led-g); }
.led.a { background: var(--led-a); }
.led.b { background: var(--led-b); }
.led.r { background: var(--led-r); }

/* Unified Top Navigation Bar */
.topbar {
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 10px; gap: 10px;
}
.brand-group { display: flex; align-items: center; gap: 9px; flex-shrink: 0; }
.brand-title { font-size: 13px; font-weight: 700; letter-spacing: 0.9px; line-height: 1; color: #191a1e; }
.brand-sub { font-size: 8px; color: #53555d; margin-top: 2px; }
.sfc-dots { display: flex; gap: 3px; align-items: center; margin-left: 2px; }
.sfc-dot { width: 8px; height: 8px; border: 1px solid #222; }

/* 4 Hardware Console Tabs */
.tab-rail {
  display: flex; align-items: center; gap: 4px;
  background: #23262d;
  border-top: 2px solid #0d0f12; border-left: 2px solid #0d0f12;
  border-right: 2px solid var(--shell-hi); border-bottom: 2px solid var(--shell-hi);
  padding: 3px;
}
.hw-tab {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 11px;
  background: #333740; color: #cfd6d2;
  border-top: 2px solid #535966; border-left: 2px solid #535966;
  border-right: 2px solid #17191e; border-bottom: 2px solid #17191e;
  font-size: 9.5px; font-weight: 700; letter-spacing: 0.3px;
  white-space: nowrap;
}
.hw-tab:hover { background: #414652; color: #fff; }
.hw-tab.active {
  background: var(--shell); color: #16181c;
  border-top: 2px solid #ffffff; border-left: 2px solid #ffffff;
  border-right: 2px solid #6e6a60; border-bottom: 2px solid #6e6a60;
  box-shadow: inset 0 -3px 0 var(--sfc-blue);
}
.hw-tab[data-tab="monitor2"].active { box-shadow: inset 0 -3px 0 var(--sfc-green); }
.hw-tab[data-tab="living"].active   { box-shadow: inset 0 -3px 0 var(--sfc-amber); }
.hw-tab[data-tab="settings"].active { box-shadow: inset 0 -3px 0 var(--sfc-red); }
.tab-pip { width: 6px; height: 6px; border: 1px solid #111; background: #5a606c; flex-shrink: 0; }
.hw-tab.active .tab-pip { background: var(--sfc-blue); }
.hw-tab[data-tab="monitor2"].active .tab-pip { background: var(--sfc-green); }
.hw-tab[data-tab="living"].active .tab-pip   { background: var(--sfc-amber); }
.hw-tab[data-tab="settings"].active .tab-pip { background: var(--sfc-red); }

.top-pills { display: flex; gap: 5px; align-items: center; flex-shrink: 0; }
.studio-link { text-decoration: none; cursor: pointer; opacity: 0.78; }
.studio-link:hover { opacity: 1; }
.studio-link.online {
  opacity: 1; color: #5af275; background: #23262d;
  border-color: #2b8a56; box-shadow: none;
}
.studio-link.online:hover { background: #1d3529; color: #8aff9f; }
.sys-pill {
  font-size: 9.5px; font-weight: 700; padding: 4px 7px;
  background: #1f2329; color: #e5ece8;
  border: 1px solid #444a55;
  display: inline-flex; align-items: center; gap: 5px;
  white-space: nowrap;
}
.sys-pill.live { color: #5af275; border-color: #2b8a56; background: #16261e; }

/* Tab Views */
.view { display: none; min-width: 0; min-height: 0; height: 100%; }
.view.active { display: grid; }

/* Color helpers */
.g { color: #39d353; } .a { color: #f2c14e; } .b { color: #79b8ff; } .r { color: #ff8c8c; }
.muted { color: #94a59f; }

/* ================================================================
   TAB 1: CONSOLE (SNES STUDIO PRO — A2 + A1 PWR SWITCH & GOLD PINS)
   ================================================================ */
.console-view {
  grid-template-columns: 320px minmax(0, 1fr);
  gap: 8px;
}

/* Wood Shelf Rack */
.shelf-rack {
  display: flex; flex-direction: column; gap: 6px;
  background: var(--wood-bg);
  background-image: repeating-linear-gradient(0deg, rgba(0,0,0,.09) 0px, rgba(0,0,0,.09) 2px, transparent 2px, transparent 10px);
  border-top: 3px solid var(--wood-hi); border-left: 3px solid var(--wood-hi);
  border-right: 3px solid var(--wood-lo); border-bottom: 3px solid var(--wood-lo);
  box-shadow: inset 0 0 0 2px #2b1d12;
  padding: 7px;
  overflow: hidden;
}
.shelf-head {
  display: flex; justify-content: space-between; align-items: center;
  background: #362315; color: #f3e6cf;
  padding: 4px 7px;
  border-top: 2px solid #1e130b; border-left: 2px solid #1e130b;
  border-right: 2px solid #876246; border-bottom: 2px solid #876246;
  font-size: 9.5px; font-weight: 700;
}
.shelf-head .sub { color: #d8be96; font-weight: 400; font-size: 8px; }
.shelf-bay {
  background: #2c1d13;
  border-top: 2px solid #19100a; border-left: 2px solid #19100a;
  border-right: 2px solid #75533a; border-bottom: 2px solid #75533a;
  padding: 5px 5px 0; display: flex; flex-direction: column; gap: 4px;
}
.wood-ledge {
  height: 8px; background: var(--wood-plank);
  border-top: 2px solid var(--wood-hi); border-bottom: 2px solid #22140b;
  margin: 2px -5px 0;
  display: flex; justify-content: space-between; padding: 0 18px;
}
.ledge-bracket { width: 12px; height: 5px; background: #363941; border-bottom: 1px solid #121418; }

.shelf-cart {
  display: grid; grid-template-columns: 32px 1fr auto; gap: 6px; align-items: center;
  padding: 4px 6px; cursor: pointer;
  background: #d6d2c8;
  border-top: 2px solid #f2efe7; border-left: 2px solid #f2efe7;
  border-right: 2px solid #635f55; border-bottom: 2px solid #635f55;
  color: #1c1d20;
}
.shelf-cart:hover { background: #eae7de; }
.sc-title { font-size: 10px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sc-sub { font-size: 8px; color: #46484f; margin-top: 1px; }
.sc-col { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; }
.state-chip {
  font-size: 7.5px; font-weight: 700; padding: 2px 5px;
  color: #d4dcd8; background: #262a31; border: 1px solid #0e1013;
  display: inline-flex; align-items: center; gap: 4px;
}
.state-chip.auto { background: #1e334d; color: #8bc0ff; border-color: #2e5ea8; }
.hit-ct { font-size: 7.5px; color: #4b473e; font-weight: 700; }

.mem-shelf-list { display: flex; flex-direction: column; gap: 4px; }
.mem-card-chip {
  background: #c9c5bb;
  border-top: 2px solid #f0ede4; border-left: 2px solid #f0ede4;
  border-right: 2px solid #625e54; border-bottom: 2px solid #625e54;
  padding: 4px 6px;
  display: grid; grid-template-columns: 18px 1fr auto; align-items: center; gap: 6px;
}
.mem-card-chip.active { background: #d6e6d8; border-right-color: #2b8a56; border-bottom-color: #2b8a56; }
.mem-card-chip .t { font-size: 9.5px; font-weight: 700; color: #1b1d20; }
.mem-card-chip .s { font-size: 7.5px; color: #464951; }
.mem-hit { font-size: 7.5px; font-weight: 700; padding: 2px 5px; background: #23272f; color: #cfd8d4; border: 1px solid #0e1013; }
.mem-hit.on { background: #1b3d2b; color: #5bf578; border-color: #2b8a56; }

.steel-bay {
  background: #2b3037;
  border-top: 2px solid #16191e; border-left: 2px solid #16191e;
  border-right: 2px solid #79808a; border-bottom: 2px solid #79808a;
  padding: 5px; display: flex; flex-direction: column; gap: 4px;
}
.clm-item {
  display: grid; grid-template-columns: 24px 1fr auto; gap: 6px; align-items: center;
  background: #3d434d;
  border-top: 1px solid #666d79; border-left: 1px solid #666d79;
  border-right: 1px solid #1e2126; border-bottom: 1px solid #1e2126;
  padding: 4px 6px; color: #edf1f0; cursor: pointer;
}
.clm-item:hover { background: #49505c; }
.clm-item.active { background: #213a2d; border-color: var(--sfc-green); }
.clm-name { font-size: 9.5px; font-weight: 700; }
.clm-sub { font-size: 7.5px; color: #b7c2be; }
.clm-rate { font-size: 8px; font-weight: 700; color: #f2c14e; text-align: right; }

/* Console Right Column */
.console-right {
  display: grid;
  grid-template-rows: 214px 72px 1fr;
  gap: 8px;
  min-width: 0; min-height: 0;
}

.console-deck {
  padding: 8px 10px;
  display: grid;
  grid-template-columns: 246px minmax(0, 1fr) 142px 262px;
  gap: 9px; align-items: stretch; min-width: 0;
}
.deck-section { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.deck-label {
  font-size: 9px; font-weight: 700; color: #34363c;
  display: flex; justify-content: space-between; align-items: center;
}

.core-bay {
  flex: 1; padding: 7px 8px;
  display: flex; flex-direction: column; justify-content: space-between;
  color: #e6ece8;
}
.core-top { display: flex; align-items: center; gap: 7px; }
.core-name { font-size: 10px; font-weight: 700; color: #fff; line-height: 1.2; }
.core-sub { font-size: 8px; color: #aeb9b5; margin-top: 2px; }
.hw-switches { display: flex; flex-direction: column; gap: 3px; }
.pwr-row {
  display: flex; align-items: center; justify-content: space-between;
  background: #14171c; border: 1px solid #353b45; padding: 2px 6px;
}
.dip-row {
  display: flex; align-items: center; justify-content: space-between;
  background: #1f252e; border: 1px solid #637082; padding: 3px 6px;
  cursor: pointer; transition: border-color 120ms, background 120ms;
}
.dip-row:hover { border-color: #f2c14e; background: #262d38; }
.dip-row.on { background: #36260f; border-color: #f2a93b; box-shadow: inset 0 0 0 1px rgba(242,169,59,0.28); }
.dip-row.unavail { opacity: 0.78; }
.dip-btn {
  display: inline-flex; align-items: center; gap: 5px;
  background: transparent; border: 0; color: #f2f6f4; font-size: 8.5px; font-weight: 700;
  letter-spacing: 0.2px; padding: 0;
}
.dip-chip {
  padding: 1px 5px; font-size: 7.4px; font-weight: 700; white-space: nowrap;
  background: #12161c; color: #b7c4bf; border: 1px solid #4c5664;
}
.dip-row.on .dip-chip { background: #d99a26; color: #191205; border-color: #ffe291; }
.dip-row.on .switch-knob { background: #f2c14e; border-top-color: #fff6cf; border-right-color: #7a580f; }
.m2-dec-pill {
  padding: 0 4px; font-size: 6.5px; font-weight: 700;
  background: #33240d; color: #f2c14e; border: 1px solid #d99a26;
}
.pwr-btn {
  display: inline-flex; align-items: center; gap: 5px;
  background: transparent; border: 0; color: #d5ded9; font-size: 8px; font-weight: 700;
}
.switch-track {
  width: 28px; height: 12px; background: #090b0d; border: 1px solid #525866;
  padding: 1px; display: flex; align-items: center; justify-content: flex-end;
}
.switch-track.off { justify-content: flex-start; }
.switch-knob {
  width: 12px; height: 8px; background: #8a867b;
  border-top: 1px solid #d4d0c5; border-right: 1px solid #3b3932;
}
.reset-btn {
  padding: 1px 5px; font-size: 7.5px; font-weight: 700; color: #1e2025;
  background: #c5c1b6; border-top: 1px solid #f0ede4; border-left: 1px solid #f0ede4;
  border-right: 1px solid #5a574e; border-bottom: 1px solid #5a574e;
}
.vents { display: flex; gap: 3px; }
.vent { width: 7px; height: 9px; background: #090b0d; border-right: 1px solid #3c424c; }
.vram-meta { display: flex; justify-content: space-between; font-size: 8px; color: #cdd6d3; }
.seg-bar {
  height: 9px; background: #0f1115; border: 1px solid #3c414a;
  display: grid; grid-template-columns: repeat(20, 1fr); gap: 1px; padding: 1px; margin: 2px 0;
}
.seg { background: #23272f; }
.seg.on-g { background: #39d353; }
.seg.on-a { background: #f2a93b; }
.seg.on-r { background: #d94c4c; }
.seg.on-b { background: #4a89e8; }

/* 3-Slot Architecture Well (Slot 0 OPSDC + Slot 1/2 Gold-Pin Bays) */
.slots-well {
  flex: 1; padding: 5px 6px;
  display: flex; flex-direction: column; gap: 4px; min-height: 0;
}
.slot0-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
)MS_UI_1";
        s += R"MS_UI_2(  background: #172030; border: 1px solid #496fa8; padding: 2px 7px;
  font-size: 7.8px; color: #dce9ff; cursor: pointer; flex-shrink: 0;
  transition: border-color 120ms, background 120ms;
}
.slot0-bar:hover { border-color: #79b8ff; background: #1c283d; }
.slot0-bar.off { background: #14171c; border-color: #3a4250; color: #95a39e; }
.slot0-bar.readonly { cursor: default; opacity: 0.86; }
.slot0-bar.readonly:hover { border-color: #3a4250; background: #14171c; }
.slot0-chip {
  padding: 0 5px; font-size: 7.2px; font-weight: 700; white-space: nowrap;
  background: #244a85; color: #e8f2ff; border: 1px solid #6ca0f0;
}
.slot0-bar.off .slot0-chip { background: #12161c; color: #8c9a95; border-color: #424c5a; }
.slots-grid {
  flex: 1; display: grid; grid-template-columns: 1fr 1fr; gap: 7px; min-height: 0;
}
.m2-opsdc-pill {
  padding: 0 4px; font-size: 6.5px; font-weight: 700;
  background: #172d4d; color: #9cc6ff; border: 1px solid #4a89e8;
}
.cart-slot {
  height: 100%; display: flex; flex-direction: column; justify-content: space-between;
  background: #14161a; border: 2px solid #353942; padding: 4px 5px;
}
.slot-head {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 8px; color: #a7b0b8; font-weight: 700;
}
.plugged-cart {
  background: #dad6cb;
  border-top: 2px solid #f4f2eb; border-left: 2px solid #f4f2eb;
  border-right: 2px solid #6b675d; border-bottom: 2px solid #6b675d;
  padding: 4px; display: flex; flex-direction: column; gap: 3px;
  color: #1a1b1f; flex: 1; margin: 3px 0 2px;
}
.cart-ribs { height: 4px; display: flex; gap: 3px; padding: 0 3px; }
.rib { flex: 1; background: #b4b0a4; border-bottom: 1px solid #7d796f; }
.plugged-sticker {
  flex: 1; border: 2px solid #222; padding: 5px 6px;
  display: flex; align-items: center; gap: 7px; color: #fff;
}
.plugged-title { font-size: 9.8px; font-weight: 700; line-height: 1.2; display: flex; align-items: center; gap: 2px; white-space: nowrap; }
.plugged-sub { font-size: 7.5px; opacity: 0.92; margin-top: 2px; white-space: nowrap; }
.cart-bar {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 7.5px; font-weight: 700; color: #404248; padding: 0 2px;
}
.pin-toggle {
  font-size: 7.5px; font-weight: 700; padding: 1px 6px;
  background: #c4c0b5; color: #2b2c32; border: 1px solid #59564e;
}
.pin-toggle.on { background: var(--sfc-amber); color: #19150b; border-color: #7c5209; }
.pcb-edge {
  height: 9px; background: #143622; border-top: 1px solid #09180f;
  display: flex; justify-content: space-around; align-items: center; padding: 0 6px;
}
.gold-pin { width: 7px; height: 5px; background: #e0b341; border-bottom: 1px solid #866512; }

.mem-bay-well { flex: 1; padding: 5px; display: flex; flex-direction: column; gap: 5px; }
.mem-slot {
  flex: 1; background: #14161a; border: 1px solid #3b404a; padding: 5px;
  display: flex; flex-direction: column; justify-content: space-between;
}
.mem-plugged {
  background: #c8c5bc; border-top: 2px solid #eceae2; border-left: 2px solid #eceae2;
  border-right: 2px solid #66635a; border-bottom: 2px solid #66635a;
  padding: 4px 5px; color: #1c1d20; font-size: 8.5px; font-weight: 700;
  display: flex; justify-content: space-between; align-items: center;
}
.mem-sub { font-size: 7.5px; color: #9ea8b0; display: flex; justify-content: space-between; align-items: center; }

.turbo-bay {
  flex: 1; padding: 6px 8px;
  display: flex; flex-direction: column; justify-content: space-between;
  color: #e6ece8;
}
.turbo-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.turbo-title { font-size: 9.5px; font-weight: 700; color: #fff; }
.turbo-chip-tag { font-size: 8px; color: #f2c14e; font-weight: 700; margin-top: 1px; }
.speedo-row { display: flex; align-items: baseline; justify-content: space-between; }
.speedo-num { font-size: 24px; font-weight: 700; color: #39d353; line-height: 1; letter-spacing: -0.5px; }
.speedo-unit { font-size: 8px; color: #aeb9b5; }
.seg-speed {
  height: 11px; background: #0e1013; border: 1px solid #3c424c;
  display: grid; grid-template-columns: repeat(22, 1fr); gap: 1px; padding: 1px; margin-top: 3px;
}
.speedo-stats { display: flex; justify-content: space-between; font-size: 8px; color: #b7c2be; }

/* Telemetry Bar */
.tele-deck {
  padding: 5px 7px;
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 7px;
}
.tele-mod {
  background: #1a1e24;
  border-top: 2px solid #0e1013; border-left: 2px solid #0e1013;
  border-right: 1px solid #f0ede4; border-bottom: 1px solid #f0ede4;
  padding: 4px 8px;
  display: flex; flex-direction: column; justify-content: space-between;
  color: #e4ece8; min-width: 0; overflow: hidden;
}
.tm-k { display: flex; justify-content: space-between; align-items: center; gap: 4px; font-size: 8px; font-weight: 700; color: #95a59f; white-space: nowrap; overflow: hidden; }
.tm-v { font-size: 11px; font-weight: 700; color: #f0f5f2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tm-s { font-size: 7.5px; line-height: 1.35; color: #a7b6b0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding-bottom: 1px; }
.tag-pill {
  padding: 0 4px; font-size: 7px; font-weight: 700; letter-spacing: 0.2px;
  border: 1px solid #355a44; background: #172b20; color: #6ee7b7;
  white-space: nowrap; flex-shrink: 0;
}
.tag-pill.off { border-color: #46515c; background: #1c222a; color: #9fb0aa; }
.tele-mod.gpu-tile { border-right-color: #2f5e45; border-bottom-color: #2f5e45; }
.tele-mod.gpu-tile .tm-s { line-height: 1.35; margin-bottom: 4px; padding-bottom: 1px; flex-shrink: 0; }
.tm-v.gpu-main { color: #6ee7b7; font-size: 11.5px; letter-spacing: 0.1px; }
.tm-v.gpu-main.hot { color: #f2b43b; }
.tm-v.gpu-main.off { color: #c7d4cf; }
.gpu-led-bar.gpu-led-wide {
  display: grid; width: 100%; grid-template-columns: repeat(10, 1fr); gap: 2px;
}
.gpu-led-bar.gpu-led-wide i { height: 5px; }

/* CRT Monitor */
.crt-frame { padding: 8px; display: flex; flex-direction: column; min-height: 0; }
.crt-screen {
  flex: 1; background: var(--crt-bg);
  border-top: 3px solid #0b0d10; border-left: 3px solid #0b0d10;
  border-right: 3px solid var(--shell-hi); border-bottom: 3px solid var(--shell-hi);
  display: flex; flex-direction: column; min-height: 0; color: var(--crt-text);
  position: relative;
}
.crt-toolbar {
  display: flex; justify-content: space-between; align-items: center; gap: 6px; min-width: 0;
  padding: 6px 10px; background: #1f252c; border-bottom: 2px solid #0f1318;
  font-size: 9.5px;
}
.crt-title {
  font-weight: 700; color: #d8e5df; display: flex; align-items: center; gap: 7px;
  min-width: 0; overflow: hidden;
}
.crt-title > span:last-child {
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.mode-toggle { display: inline-flex; background: #13171c; border: 1px solid #44505f; flex-shrink: 0; }
.mode-toggle button {
  padding: 4px 9px; font-size: 9px; font-weight: 700; border: 0;
  background: transparent; color: #95a59f; display: inline-flex; align-items: center; gap: 5px;
}
.mode-toggle button.active { background: var(--sfc-green); color: #fff; }

.session-log {
  flex: 1; overflow-y: auto; padding: 8px 14px 10px;
  display: flex; flex-direction: column; gap: 6px;
}
.session-meta {
  display: flex; justify-content: space-between; align-items: center;
  padding: 5px 9px; background: #1c242d; border: 1px solid #354251; font-size: 9.5px;
}
.live-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 8px; background: #193b28; border: 1px solid #39d353;
  color: #6df784; font-weight: 700; font-size: 9px;
}
.msg-block { display: flex; flex-direction: column; gap: 4px; }
.msg-head { font-size: 9px; font-weight: 700; color: #95a59f; display: flex; align-items: center; gap: 10px; }
.msg-head-right { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; }
.msg-body {
  padding: 8px 11px; font-size: 11px; line-height: 1.44;
  background: #202730; border: 1px solid #35414f;
}
.msg-body.pi-user { background: #1d2d44; border-color: #365684; color: #edf3fb; }
.tools-strip { display: flex; flex-wrap: wrap; gap: 6px; }
.tool-pill {
  padding: 4px 8px; background: #1d242d; border: 1px solid #445364;
  font-size: 9.5px; color: #dce7e2; font-weight: 700;
}
.tool-pill .ok { color: #39d353; }
.think-box { border: 1px solid #594b26; background: #15191f; }
.think-box summary {
  padding: 4px 9px; cursor: pointer; list-style: none;
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 9px; font-weight: 700; color: #e2b857;
}
.think-sum-right { display: inline-flex; align-items: center; gap: 7px; flex-shrink: 0; }
.think-content {
  padding: 6px 9px; border-top: 1px solid #353944;
  color: #adb9b3; font-size: 10px; line-height: 1.5;
}
.ans-content { white-space: pre-wrap; word-break: break-word; line-height: 1.5; }
.ans-placeholder { color: #8fa19b; }
.blk-tail {
  max-height: 4.5em; overflow-y: auto; overflow-x: hidden;
  white-space: pre-wrap; word-break: break-word; line-height: 1.5;
  scrollbar-width: thin; scrollbar-color: #3a4654 #101419;
}
.blk-tail.blk-expanded { max-height: none; overflow-y: visible; }
.blk-tail::-webkit-scrollbar { width: 5px; }
.blk-tail::-webkit-scrollbar-track { background: #101419; }
.blk-tail::-webkit-scrollbar-thumb { background: #3a4654; }
.blk-toggle-btn {
  display: none; align-items: center;
  background: #171d25; color: #9ec0b5; border: 1px solid #384655;
  padding: 0 5px; font-size: 7.5px; font-weight: 700; line-height: 1.45;
  letter-spacing: 0.25px; cursor: pointer; white-space: nowrap; flex-shrink: 0;
}
.blk-toggle-btn:hover { background: #222b36; color: #edf4f0; border-color: #5b7188; }
.blk-toggle-btn.expanded { background: #1d334f; color: #9cc6ff; border-color: #4a89e8; }
.blk-toggle-btn.think { background: #241e12; color: #e2b857; border-color: #6b5624; }
.blk-toggle-btn.think.expanded { background: #3a2d12; color: #ffd97d; border-color: #c9972c; }
.autoscroll-btn { border-color: #3c4654; background: #1a1f26; color: #849690; }
.autoscroll-btn.on { border-color: #2b8a56; background: #163322; color: #6ef785; }
.autoscroll-btn.off { border-color: #3c4654; background: #1a1f26; color: #849690; }
.autoscroll-btn.paused { border-color: #d99a26; background: #36260f; color: #f7c95e; }
pre.code {
  margin-top: 6px; background: #0f1318; border: 1px solid #333e4c;
  padding: 7px 10px; font-size: 10px; line-height: 1.42; color: #dce5e1;
}
.kw { color: #79b8ff; font-weight: 700; } .cm { color: #7b8894; }
.del { display: block; background: rgba(198,55,55,.18); color: #ffb5b5; padding: 0 3px; }
.add { display: block; background: rgba(43,138,86,.22); color: #9ff7bd; padding: 0 3px; }
.msg-footer {
  font-size: 9px; color: #8ea39b; display: flex; gap: 10px; align-items: center;
}
.msg-footer strong { color: #39d353; }

.composer {
  display: none; gap: 7px; align-items: center;
  padding: 7px 10px; background: #1d2229; border-top: 2px solid #0e1115;
}
.composer.show { display: flex; }
.composer > input {
  flex: 1; min-width: 140px; height: 28px;
  background: #101419; color: #edf2f0; border: 2px solid #3a4452;
  padding: 0 10px; font-size: 11px; outline: none;
}
.composer > input:focus { border-color: var(--sfc-blue); }
.send-btn {
  font-size: 10px; font-weight: 700; padding: 6px 14px;
  background: var(--sfc-red); color: #fff;
  border-top: 2px solid #ee7e7e; border-left: 2px solid #ee7e7e;
  border-right: 2px solid #721818; border-bottom: 2px solid #721818;
}

.status-strip {
  display: flex; justify-content: space-between;
  padding: 5px 4px 0; font-size: 8.5px; color: #3c3e45; font-weight: 700;
}
.toast { color: var(--sfc-green); }

/* ================================================================
   TAB 2: 2ND MONITOR (A4 WIDESCREEN PI OBSERVABILITY COCKPIT)
   ================================================================ */
.m2-view {
  grid-template-columns: 214px minmax(0, 1fr);
  grid-template-rows: 86px minmax(0, 1fr);
  gap: 8px;
}
.m2-deck {
  grid-column: 1 / 3;
  padding: 6px 9px;
  display: grid;
  grid-template-columns: 238px minmax(0, 1fr) 164px 236px;
  gap: 9px; align-items: stretch; min-width: 0;
}
.mini-bay {
  padding: 6px 8px; color: #e6ece9;
  display: flex; flex-direction: column; justify-content: space-between;
}
.mb-hd { display: flex; justify-content: space-between; font-size: 7.5px; color: #9eaab0; font-weight: 700; }
.mb-title { font-size: 10px; font-weight: 700; color: #fff; }
.mb-sub { font-size: 8px; color: #a7b4af; }
.mini-seg {
  height: 7px; background: #0e1013; border: 1px solid #3a404a;
  display: grid; grid-template-columns: repeat(20, 1fr); gap: 1px; padding: 1px;
}
.ms { background: #22262f; } .ms.c { background: #3f7ae0; } .ms.g { background: #39d353; }

.slots-horiz { padding: 4px; display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.slot-pill {
  background: #dad6cb;
  border-top: 2px solid #f4f2eb; border-left: 2px solid #f4f2eb;
  border-right: 2px solid #6b675d; border-bottom: 2px solid #6b675d;
  padding: 3px 6px; display: flex; flex-direction: column; justify-content: space-between;
  color: #1c1d20;
}
.sp-hd { display: flex; justify-content: space-between; align-items: center; font-size: 7.5px; font-weight: 700; color: #43464d; }
.sp-label {
  display: flex; align-items: center; gap: 4px;
  padding: 3px 6px; border: 1px solid #222; color: #fff; font-weight: 700; font-size: 9.5px;
}
.sp-foot { display: flex; justify-content: space-between; align-items: center; font-size: 7.5px; font-weight: 700; color: #3c3e45; }

.mem-mini-well { padding: 4px; display: flex; flex-direction: column; gap: 3px; justify-content: center; }
.mm-row {
  flex: 1; background: #14171c; border: 1px solid #353b46; padding: 3px 6px;
  display: flex; justify-content: space-between; align-items: center; color: #dce6e1; font-size: 8px;
}
.mm-row b { color: #5af275; }

.turbo-horiz {
  padding: 5px 8px; color: #e6ece9;
  display: flex; flex-direction: column; justify-content: space-between;
}
.th-top { display: flex; justify-content: space-between; align-items: baseline; }
.th-name { font-size: 8.5px; font-weight: 700; color: #f2c14e; }
)MS_UI_2";
        s += R"MS_UI_3(.th-spd { font-size: 22px; font-weight: 700; color: #39d353; line-height: 1; }
.th-unit { font-size: 7.5px; color: #a7b4af; }
.th-bot { display: flex; justify-content: space-between; font-size: 7.5px; color: #b8c4be; }

.m2-rail {
  background: var(--wood-bg);
  border-top: 3px solid var(--wood-hi); border-left: 3px solid var(--wood-hi);
  border-right: 3px solid var(--wood-lo); border-bottom: 3px solid var(--wood-lo);
  box-shadow: inset 0 0 0 2px #2b1d12;
  padding: 7px; display: flex; flex-direction: column; gap: 6px; overflow: hidden;
}
.sr-hd {
  background: #3c281a; color: #f3e6cf;
  padding: 4px 6px; border: 2px solid #26180f;
  display: flex; justify-content: space-between; font-size: 8.5px; font-weight: 700;
}
.sr-bay { background: #2f2016; border: 2px solid #1f140d; padding: 5px; display: flex; flex-direction: column; gap: 4px; }
.sr-cart {
  background: #d5d1c7;
  border-top: 2px solid #efece3; border-left: 2px solid #efece3;
  border-right: 2px solid #666258; border-bottom: 2px solid #666258;
  padding: 4px 5px; display: grid; grid-template-columns: 6px 1fr; gap: 6px; cursor: pointer;
}
.sr-cart:hover { background: #ebe8df; }
.sr-bar { border: 1px solid #222; }
.sr-name { font-size: 9px; font-weight: 700; color: #1a1b1f; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sr-meta { font-size: 7.5px; color: #474a52; display: flex; justify-content: space-between; margin-top: 1px; }
.sr-tag { font-weight: 700; color: #2b2f38; } .sr-tag.auto { color: #1e4d91; }
.sr-steel { background: #2c3138; border: 2px solid #181b20; padding: 5px; display: flex; flex-direction: column; gap: 4px; }
.sr-clm {
  background: #3c424c; border: 1px solid #1e2126; padding: 4px 6px;
  color: #e9efec; cursor: pointer;
  display: flex; justify-content: space-between; align-items: center; font-size: 8px;
}
.sr-clm.active { background: #213a2d; border-color: var(--sfc-green); }
.sr-clm b { color: #f2c14e; }
.sr-mem {
  background: #c8c4ba; border: 2px solid #5e5a50; border-top-color: #f0ede4; border-left-color: #f0ede4;
  padding: 4px 6px; font-size: 8.5px; display: flex; justify-content: space-between; align-items: center;
}
.sr-note {
  margin-top: auto; background: #3c281a; border: 2px solid #26180f;
  padding: 6px; font-size: 8px; color: #e8d7bc; line-height: 1.4;
}

.cockpit-frame { padding: 8px; display: flex; flex-direction: column; min-height: 0; min-width: 0; }
.cockpit-crt {
  flex: 1; background: var(--crt-bg);
  border-top: 3px solid #0b0d10; border-left: 3px solid #0b0d10;
  border-right: 3px solid var(--shell-hi); border-bottom: 3px solid var(--shell-hi);
  display: flex; flex-direction: column; min-height: 0; min-width: 0; color: var(--crt-text);
}
.cp-split { flex: 1; min-height: 0; min-width: 0; display: grid; grid-template-columns: minmax(0, 1.72fr) minmax(0, 1fr); }
.pi-stream {
  border-right: 2px solid #262e38;
  padding: 12px 15px; display: flex; flex-direction: column; gap: 9px; overflow-y: auto; min-width: 0;
}
.tool-stack { display: flex; flex-direction: column; gap: 4px; }
.tool-item {
  padding: 5px 9px; background: #1b222b; border: 1px solid #344151;
  font-size: 9.5px; display: flex; justify-content: space-between; color: #d8e5e0;
}
.tool-item .ok { color: #39d353; font-weight: 700; }
.tool-item .dim { color: #8da099; }
.stream-cursor { display: inline-block; width: 7px; height: 12px; background: #39d353; vertical-align: -2px; margin-left: 3px; }

.tele-rail {
  padding: 10px 11px; display: flex; flex-direction: column; gap: 8px;
  background: #12161a; overflow: hidden; min-width: 0;
}
.t-card {
  background: #191f26; border: 1px solid #2e3743; padding: 8px 10px;
  display: flex; flex-direction: column; gap: 5px;
}
.t-hd { display: flex; justify-content: space-between; align-items: center; font-size: 8px; font-weight: 700; color: #93a49e; }
.t-big { font-size: 21px; font-weight: 700; color: #39d353; line-height: 1; }
.kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px 10px; font-size: 9px; }
.kv-item { display: flex; flex-direction: column; gap: 1px; }
.kv-k { font-size: 7.5px; color: #849690; }
.kv-v { font-size: 10px; font-weight: 700; color: #e8f1ec; }
.spark-wrap {
  height: 44px; background: #0f1318; border: 1px solid #2b3440;
  padding: 3px; display: flex; align-items: flex-end; gap: 2px;
}
.s-bar { flex: 1; background: #2b8a56; }
.s-bar.hi { background: #39d353; }
.s-bar.pk { background: #f2c14e; }
.ctx-bar { height: 8px; background: #0f1318; border: 1px solid #2d3642; display: flex; overflow: hidden; }
.ctx-fill-pre { background: #2e5ea8; } .ctx-fill-th { background: #d99a26; } .ctx-fill-an { background: #39d353; }
.vram-stack { height: 9px; background: #0f1318; border: 1px solid #2d3642; display: flex; overflow: hidden; gap: 1px; }
.v-core { background: #2e5ea8; } .v-cart { background: #f2b43b; } .v-kv { background: #39d353; }

.route-log { display: flex; flex-direction: column; gap: 3px; font-size: 8.5px; }
.rl-row {
  display: grid; grid-template-columns: 44px 1fr auto; gap: 6px;
  padding: 3px 5px; background: #13181e; border-left: 2px solid #2b8a56; color: #cbd7d2;
}
.rl-row.a { border-left-color: #d99a26; } .rl-row.b { border-left-color: #2e5ea8; }
.rl-ts { color: #7e8f89; } .rl-tag { color: #f2c14e; font-weight: 700; }

/* ================================================================
   TAB 3: LIVING CORE & TRAINING COMMAND CENTER (v4 DUAL-TARGET)
   Shared panel/button helpers kept intact for Tab 4 Settings.
   ================================================================ */
.view-banner {
  display: flex; justify-content: space-between; align-items: center;
  padding: 0 10px;
}
.vb-left { display: flex; align-items: center; gap: 8px; font-size: 10px; font-weight: 700; color: #1c1e22; }
.vb-right { display: flex; align-items: center; gap: 6px; font-size: 8.5px; font-weight: 700; }
.chip-dark {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 7px; background: #1e2329; color: #e5eee9; border: 1px solid #444d59;
  font-size: 8.5px; font-weight: 700; white-space: nowrap;
}
.chip-dark.ok { color: #6ef785; border-color: #2b8a56; background: #16281e; }
.chip-dark.warn { color: #f2c14e; border-color: #8f6510; background: #292112; }
.chip-dark.err { color: #ff9494; border-color: #9e2d2d; background: #2b1515; }

.wb-panel {
  padding: 7px; display: flex; flex-direction: column; gap: 5px; min-height: 0; min-width: 0;
}
.wb-hd {
  display: flex; justify-content: space-between; align-items: center;
  padding-bottom: 3px; border-bottom: 2px solid #aba79b;
  font-size: 9.5px; font-weight: 700; color: #202226; gap: 6px;
}
.wb-hd .badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 1px 6px; background: #1f242b; color: #dbe6e0; border: 1px solid #0e1013;
  font-size: 8px; white-space: nowrap;
}
.wb-hd .badge.g-b { background: #193b28; color: #6ef785; border-color: #2b8a56; }
.wb-hd .badge.a-b { background: #362810; color: #f2c14e; border-color: #9e6e12; }
.wb-hd .badge.b-b { background: #172b45; color: #8ec1ff; border-color: #2e5ea8; }
.wb-hd .badge.r-b { background: #3a1919; color: #ff9c9c; border-color: #a63232; }

.wb-well {
  flex: 1; padding: 8px 10px; color: var(--crt-text);
  display: flex; flex-direction: column; justify-content: space-between; gap: 6px;
  min-height: 0; min-width: 0;
}

.stat-row-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
.stat-row-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
.stat-box {
  background: #171c22; border: 1px solid #2f3844; padding: 4px 6px;
  display: flex; flex-direction: column; gap: 1px; min-width: 0;
}
.sb-k { font-size: 7px; color: #8fa19b; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sb-v { font-size: 13px; font-weight: 700; color: #f1f6f3; line-height: 1.1; white-space: nowrap; }
.sb-s { font-size: 7px; color: #96a8a2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

.bucket-grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px;
  background: #14181e; border: 1px solid #2c3540; padding: 5px 8px;
}
.bk-row { display: flex; flex-direction: column; gap: 2px; }
.bk-top { display: flex; justify-content: space-between; font-size: 8px; }
.bk-bar { height: 5px; background: #0c0f13; border: 1px solid #2d3540; }
.bk-fill { height: 100%; }

.arch-table { display: flex; flex-direction: column; gap: 2px; }
.arch-row {
  display: grid; grid-template-columns: 98px 1fr auto; gap: 6px; align-items: center;
  background: #161b21; border: 1px solid #2f3844; padding: 2px 6px; font-size: 7.8px;
}
.arch-row.hi { border-left: 3px solid #2e5ea8; }
.arch-row.cy { border-left: 3px solid #5da9ff; }
.arch-row.am { border-left: 3px solid #d99a26; }
.arch-row.gr { border-left: 3px solid #2b8a56; }
.arch-lbl { font-weight: 700; color: #a7b7b1; font-size: 7px; }
.arch-val { color: #eef4f1; font-weight: 700; font-size: 7.8px; line-height: 1.12; }
.arch-sub { font-size: 6.6px; color: #93a49e; font-weight: 400; margin-top: 1px; line-height: 1.08; }

.pill-sm {
  padding: 1px 5px; font-size: 7.5px; font-weight: 700;
  border: 1px solid #3c4755; background: #212832; color: #d8e4df;
  white-space: nowrap; display: inline-flex; align-items: center; gap: 3px;
}
.pill-sm.g-p { background: #193b28; border-color: #39d353; color: #6ef785; }
.pill-sm.a-p { background: #362810; border-color: #d99a26; color: #f2c14e; }
.pill-sm.b-p { background: #182e4a; border-color: #5da9ff; color: #9cc6ff; }
.pill-sm.r-p { background: #3a1919; border-color: #d94c4c; color: #ff9c9c; }

.prog-box {
  background: #14181e; border: 1px solid #2d3642; padding: 4px 7px;
  display: flex; flex-direction: column; gap: 2px;
}
.prog-hd { display: flex; justify-content: space-between; font-size: 7.5px; font-weight: 700; align-items: center; }
.prog-track {
  height: 7px; background: #0c0f13; border: 1px solid #3a4452; padding: 1px;
  display: grid; grid-template-columns: repeat(24, 1fr); gap: 1px;
}
.pseg { background: #20252d; } .pseg.on { background: #d99a26; } .pseg.hi { background: #39d353; } .pseg.bl { background: #4a89e8; }

.action-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  padding-top: 3px; border-top: 1px solid #2d3642; flex-shrink: 0;
}
.btn-group { display: flex; align-items: center; gap: 5px; }
.snes-btn {
  padding: 4px 9px; font-size: 8.5px; font-weight: 700;
  background: #cfcbc0; color: #191a1e;
  border-top: 2px solid #f4f2eb; border-left: 2px solid #f4f2eb;
  border-right: 2px solid #59554b; border-bottom: 2px solid #59554b;
  display: inline-flex; align-items: center; gap: 4px; white-space: nowrap;
}
.snes-btn:hover { background: #e3e0d7; }
.snes-btn:disabled { opacity: 0.45; cursor: not-allowed; }
.snes-btn.primary-a {
  background: var(--sfc-amber); color: #1c1506;
  border-top-color: #f8d882; border-left-color: #f8d882;
  border-right-color: #7c5209; border-bottom-color: #7c5209;
}
.snes-btn.primary-b {
  background: var(--sfc-blue); color: #fff;
  border-top-color: #79a8f0; border-left-color: #79a8f0;
  border-right-color: #163361; border-bottom-color: #163361;
}
.snes-btn.primary-g {
  background: var(--sfc-green); color: #fff;
  border-top-color: #63c98d; border-left-color: #63c98d;
  border-right-color: #124729; border-bottom-color: #124729;
}
.snes-btn.danger {
  background: var(--sfc-red); color: #fff;
  border-top-color: #ee8282; border-left-color: #ee8282;
  border-right-color: #701919; border-bottom-color: #701919;
}
.snes-btn.ghost {
  background: #252b34; color: #d5e0db;
  border-top-color: #485261; border-left-color: #485261;
  border-right-color: #101318; border-bottom-color: #101318;
}

/* v4 Tab 3 Grid: 830px total = 32 + 94 + 670 + 16 + 18(gaps) */
.lc-view {
  grid-template-rows: 32px 94px minmax(0, 1fr) 16px;
  gap: 6px;
  overflow: hidden;
}

/* Preview Mode Switch in top bezel */
.preview-switch {
  display: inline-flex; background: #23262d; border: 1px solid #0d0f12; padding: 2px; gap: 2px;
}
.preview-switch button {
  padding: 2px 8px; font-size: 8px; font-weight: 700; border: 0;
  background: transparent; color: #aab5b0; display: inline-flex; align-items: center; gap: 4px;
  white-space: nowrap;
}
.preview-switch button.active.g4 { background: #1c3a5e; color: #9cc6ff; border: 1px solid #4a89e8; }
.preview-switch button.active.loc { background: #193b28; color: #6ef785; border: 1px solid #39d353; }

/* Dual-Hardware Telemetry Bar (expands Local + collapses Remote pill in Offline mode) */
.hw-bar {
  display: grid; grid-template-columns: 1fr 1fr; gap: 8px; min-height: 0;
}
.hw-bar.local-only {
  grid-template-columns: 1fr 226px;
}
.remote-collapsed {
  padding: 6px 9px; display: flex; flex-direction: column; justify-content: center; gap: 5px;
  min-width: 0;
}
.rc-pill {
  background: #1a1f26; border: 1px solid #3c4654; padding: 5px 8px;
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  color: #cdd8d3; font-size: 7.8px; font-weight: 700; white-space: nowrap;
}
.rc-sub { font-size: 6.8px; color: #52565e; text-align: center; line-height: 1.25; }
.prov-toggle {
  display: inline-flex; background: #14181e; border: 1px solid #3b4656; padding: 1px; gap: 1px;
}
.prov-toggle button {
  border: 0; background: transparent; color: #90a29c; font-size: 7px; font-weight: 700;
  padding: 1px 5px; white-space: nowrap;
}
.prov-toggle button.active { background: #2e5ea8; color: #fff; }
.prov-toggle button.active.ssh { background: #2b8a56; color: #fff; }
.preset-grid-5 { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px; }
.preset-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px; }
.preset-grid-5 .job-card, .preset-grid-3 .job-card { padding: 4px 5px; gap: 1px; }
.preset-grid-5 .jc-title { font-size: 7.6px; line-height: 1.15; }
.preset-grid-5 .jc-sub { font-size: 6.5px; line-height: 1.15; }
.preset-grid-5 .jc-cost { font-size: 6.7px; }
.preset-grid-3 .jc-title { font-size: 8px; line-height: 1.15; }
.preset-grid-3 .jc-sub { font-size: 6.7px; line-height: 1.15; }
)MS_UI_3";
        s += R"MS_UI_4(.preset-grid-3 .jc-cost { font-size: 7px; }

/* Tab 1/2 pi Drift Circuit-Breaker Micro-Badges */
.cb-strip { display: inline-flex; align-items: center; gap: 4px; margin-left: auto; margin-right: 10px; }
.cb-pill {
  display: inline-flex; align-items: center; gap: 3px;
  padding: 2px 5px; font-size: 7.2px; font-weight: 700;
  background: #142a1d; color: #6ef785; border: 1px solid #2b8a56;
  white-space: nowrap; cursor: pointer;
}
.cb-pill.trip {
  background: #3b1919; color: #ff9c9c; border-color: #d94c4c;
}
.hw-card {
  padding: 5px 8px; display: flex; flex-direction: column; gap: 4px; min-width: 0;
}
.hw-card-hd {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 9px; font-weight: 700; color: #191a1e; gap: 6px;
}
.hw-title { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; }
.hw-well {
  flex: 1; padding: 5px 8px; color: var(--crt-text);
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
}
.hw-metrics {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; flex: 1; align-items: center;
}
.hw-metrics.g4-cols {
  grid-template-columns: 76px 118px 94px 1fr; gap: 8px;
}
.hw-m { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.hw-mk { font-size: 7px; color: #8fa19b; font-weight: 700; white-space: nowrap; }
.hw-mv { font-size: 11px; font-weight: 700; color: #f0f6f3; white-space: nowrap; line-height: 1.05; }
.hw-ms { font-size: 7px; color: #95a7a1; white-space: nowrap; }
.hw-bar-seg {
  height: 6px; background: #0d1014; border: 1px solid #353d49;
  display: grid; grid-template-columns: repeat(12, 1fr); gap: 1px; padding: 1px;
}
.hs { background: #1e242c; }
.hs.g { background: #39d353; }
.hs.a { background: #f2b43b; }
.hs.b { background: #5da9ff; }
.hs.r { background: #ef5350; }

.engine-badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 7px; font-size: 8px; font-weight: 700;
  border: 1px solid #2b8a56; background: #162a1f; color: #6ef785;
  white-space: nowrap;
}
.engine-badge.paused {
  border-color: #c98c1c; background: #36270e; color: #f7c95e;
}
.g4-state-btn {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 7px; font-size: 8px; font-weight: 700;
  border: 1px solid #2b8a56; background: #162a1f; color: #6ef785;
  white-space: nowrap;
}
.g4-state-btn.stopped { border-color: #545d6b; background: #20252c; color: #c4cfcb; }
.g4-state-btn.idle { border-color: #c98c1c; background: #36270e; color: #f7c95e; }

.sync-led-btn {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 3px 6px; font-size: 7.5px; font-weight: 700;
  background: #142a1d; color: #6ef785; border: 1px solid #2b8a56;
  white-space: nowrap;
}
.sync-led-btn.warn {
  background: #36250f; color: #f7c95e; border-color: #c98c1c;
}
.sync-led-btn.off {
  background: #1c2128; color: #a7b5af; border-color: #414b59;
}

.kill-btn {
  padding: 6px 9px; font-size: 8.5px; font-weight: 700;
  background: #c62828; color: #fff;
  border-top: 2px solid #f07b7b; border-left: 2px solid #f07b7b;
  border-right: 2px solid #631111; border-bottom: 2px solid #631111;
  white-space: nowrap; flex-shrink: 0;
  display: inline-flex; align-items: center; gap: 4px;
}
.kill-btn:hover { background: #dc3535; }
.kill-btn.safe {
  background: #2f353f; color: #9aa7a2;
  border-top-color: #505865; border-left-color: #505865;
  border-right-color: #16191f; border-bottom-color: #16191f;
}

/* Main Split Body: 55% Left / 45% Right */
.t3-split {
  display: grid;
  grid-template-columns: 1.22fr 1fr;
  gap: 8px;
  min-height: 0;
}

/* Left Column: Target Switch + Presets + Live Run CRT */
.t3-left {
  display: grid;
  grid-template-rows: auto auto minmax(0, 1fr);
  gap: 6px;
  padding: 7px;
  min-height: 0;
}
.target-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding-bottom: 4px; border-bottom: 2px solid #aba79b;
}
.target-switch {
  display: inline-flex; background: #23262d; padding: 2px; gap: 2px;
  border-top: 2px solid #0d0f12; border-left: 2px solid #0d0f12;
  border-right: 1px solid #f2f0e8; border-bottom: 1px solid #f2f0e8;
}
.target-switch button {
  padding: 4px 10px; font-size: 8.5px; font-weight: 700; border: 0;
  background: transparent; color: #aab5b0; display: inline-flex; align-items: center; gap: 5px;
  white-space: nowrap;
}
.target-switch button.active.local {
  background: #1b3d2b; color: #6ef785; box-shadow: inset 0 -2px 0 #39d353;
}
.target-switch button.active.g4 {
  background: #17304f; color: #9cc6ff; box-shadow: inset 0 -2px 0 #5da9ff;
}

/* Presets Area */
.presets-well {
  padding: 6px 8px; display: flex; flex-direction: column; gap: 5px; color: var(--crt-text);
}
.preset-group-hd {
  display: flex; justify-content: space-between; align-items: center; font-size: 8px; font-weight: 700;
}
.vram-tag {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 1px 6px; font-size: 7.5px; font-weight: 700; border: 1px solid #2b8a56;
  background: #142a1e; color: #6ef785;
}
.vram-tag.excl { border-color: #c98c1c; background: #33240d; color: #f7c95e; }
.vram-tag.cloud { border-color: #4a89e8; background: #142740; color: #9cc6ff; }

.preset-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
.preset-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; }

.job-card {
  background: #171c22; border: 1px solid #303a47; padding: 5px 7px;
  display: flex; flex-direction: column; justify-content: space-between; gap: 2px;
  cursor: pointer; text-align: left; color: var(--crt-text); min-width: 0;
}
.job-card:hover { background: #1f2630; border-color: #4d5b6e; }
.job-card.sel { background: #172a42; border-color: #5da9ff; box-shadow: inset 0 0 0 1px #2e5ea8; }
.job-card.sel-g { background: #142a1e; border-color: #39d353; box-shadow: inset 0 0 0 1px #2b8a56; }
.job-card.sel-a { background: #302410; border-color: #f2b43b; box-shadow: inset 0 0 0 1px #9c6f16; }
.jc-title { font-size: 8.5px; font-weight: 700; color: #f1f6f3; line-height: 1.2; }
.jc-sub { font-size: 7px; color: #97a8a2; line-height: 1.2; }
.jc-cost { font-size: 7.5px; font-weight: 700; color: #f2c14e; margin-top: 1px; }
.jc-cost.free { color: #5bf578; }

.excl-box {
  background: #231c11; border: 1px solid #8a6117; padding: 6px 8px;
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
}
.safety-strip {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  padding-top: 4px; border-top: 1px solid #2b3440; flex-wrap: nowrap;
}
.sf-grp { display: flex; align-items: center; gap: 5px; }
.cap-btn {
  padding: 2px 7px; font-size: 7.5px; font-weight: 700;
  background: #232018; color: #f2c14e; border: 1px solid #9c6f16;
  white-space: nowrap;
}
.sf-toggle {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 6px; font-size: 7.5px; font-weight: 700;
  background: #14291d; color: #6ef785; border: 1px solid #2b8a56;
  white-space: nowrap;
}
.sf-toggle.off { background: #1e232a; color: #99a7a2; border-color: #46505d; }

/* Active Run Live Monitor CRT */
.run-crt {
  background: #111519;
  border-top: 3px solid #090b0d; border-left: 3px solid #090b0d;
  border-right: 2px solid var(--shell-hi); border-bottom: 2px solid var(--shell-hi);
  display: flex; flex-direction: column; min-height: 0; color: var(--crt-text);
  overflow: hidden;
}
.run-crt-hd {
  background: #1b2128; border-bottom: 2px solid #0d1014;
  padding: 5px 9px; display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 8.5px;
}
.run-crt-body {
  flex: 1; padding: 7px 9px; display: flex; flex-direction: column; gap: 6px; min-height: 0;
}
.run-metrics-row {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  background: #171c22; border: 1px solid #2c3542; padding: 4px 8px; font-size: 8.5px;
}
.rm-item { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
.rm-k { color: #8fa19b; font-size: 7.5px; }
.rm-v { font-weight: 700; color: #f0f6f3; }

.chart-box {
  background: #0d1115; border: 1px solid #28313d; padding: 5px 8px;
  display: flex; flex-direction: column; gap: 3px; flex: 1; min-height: 112px;
}
.chart-hd {
  display: flex; justify-content: space-between; align-items: center; font-size: 7.5px; font-weight: 700;
}
.chart-legend { display: flex; align-items: center; gap: 10px; }
.lg-dot { display: inline-block; width: 10px; height: 3px; vertical-align: middle; margin-right: 3px; }
.spark-svg { width: 100%; height: 158px; display: block; flex: 1; min-height: 110px; }

/* Opus-#13 Live Health Badges Strip */
.opus-strip {
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px;
}
.opus-badge {
  background: #13221a; border: 1px solid #2b6e46; padding: 3px 5px;
  display: flex; flex-direction: column; gap: 1px; min-width: 0;
}
.opus-badge.warn { background: #2c2210; border-color: #a6781b; }
.ob-k { font-size: 6.5px; color: #9ec4ac; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ob-v { font-size: 8px; font-weight: 700; color: #e9f5ee; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; display: flex; align-items: center; gap: 3px; }
.ok-sq { color: #39d353; font-weight: 700; }

/* Live Tail Log */
.tail-box {
  background: #0b0e12; border: 1px solid #28313d; padding: 4px 7px;
  display: flex; flex-direction: column; gap: 2px; flex-shrink: 0;
}
.tail-hd {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 7px; font-weight: 700; color: #8fa19b;
}
.tail-lines {
  font-size: 8px; line-height: 1.38; color: #c7d6d0;
  white-space: nowrap; overflow: hidden;
}
.tail-lines.expanded {
  max-height: 104px; overflow-y: auto; white-space: pre-wrap;
}
.tail-lines .ts { color: #6e7f89; }
.tail-lines .tag-g { color: #5bf578; font-weight: 700; }
.tail-lines .tag-a { color: #f2c14e; font-weight: 700; }
.tail-lines .tag-b { color: #79b8ff; font-weight: 700; }
.tail-expand-btn {
  background: #1b222a; border: 1px solid #3c4755; color: #cdd9d4;
  padding: 0 5px; font-size: 6.5px; font-weight: 700;
}

/* Right Column: 4 Compact Living Core Cards (exact 670px budget, zero clipping) */
.t3-right {
  display: grid;
  grid-template-rows: 142px 212px 164px minmax(0, 1fr);
  gap: 5px;
  min-height: 0;
}
.t3-right .wb-panel { padding: 4px 7px; gap: 2px; }
.t3-right .wb-hd { padding-bottom: 2px; font-size: 9px; }
.t3-right .wb-well { padding: 3px 6px; gap: 2px; overflow: hidden; }
.t3-right .stat-box { padding: 2px 5px; gap: 0; }
.t3-right .sb-v { font-size: 11px; line-height: 1.08; }
.t3-right .bucket-grid { padding: 2px 6px; gap: 2px 10px; }

/* Canary-64 Grid */
.canary-top {
  display: grid; grid-template-columns: 108px 1fr; gap: 6px; align-items: stretch; min-height: 0;
}
.gate-badge {
  background: #143222; border: 2px solid #39d353;
  padding: 4px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;
}
.gate-big { font-size: 16px; font-weight: 700; color: #5bf578; line-height: 1; }
.gate-lbl { font-size: 7.5px; font-weight: 700; color: #b7f5c3; margin-top: 2px; }
.gate-sub { font-size: 6.8px; color: #8ad69a; margin-top: 1px; }
.domain-bars {
  display: flex; flex-direction: column; justify-content: space-between; gap: 2px;
  background: #14181e; border: 1px solid #2c3540; padding: 4px 6px;
}
.dom-row {
  display: grid; grid-template-columns: 146px 1fr 32px; gap: 5px; align-items: center; font-size: 7.3px; line-height: 1.15;
}
.dom-leds { display: grid; grid-template-columns: repeat(16, 1fr); gap: 1px; }
.dled { height: 5px; background: #262c36; border: 1px solid #0e1116; }
.dled.on { background: #39d353; }
.dled.b-on { background: #5da9ff; }
.dled.unused { background: transparent; border-color: transparent; }

.mtp-heal-box {
  background: #151b22; border: 1px solid #33404f; padding: 3px 7px;
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
}

.mem-cards-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
.mc-tile {
  background: #161b21; border: 1px solid #33404f; padding: 3px 6px;
  display: flex; flex-direction: column; gap: 0;
}
.mc-tile .n { font-size: 7.8px; font-weight: 700; color: #f0f5f2; display: flex; justify-content: space-between; align-items: center; }
.mc-tile .v { font-size: 10px; font-weight: 700; color: #79b8ff; line-height: 1.15; }
.mc-tile .s { font-size: 6.7px; color: #90a29c; }

/* ================================================================
   TAB 4: SETTINGS (2×2 SNES HARDWARE CONTROL PANEL)
   ================================================================ */
.set-view {
  grid-template-rows: 38px 1fr 22px;
  gap: 8px;
}
.set-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: 1fr 1fr;
  gap: 8px;
  min-height: 0;
}
.cfg-row {
  display: grid; grid-template-columns: 180px 1fr; gap: 10px; align-items: center;
  padding: 5px 0; border-bottom: 1px solid #262e38; font-size: 9.5px;
}
.cfg-row:last-child { border-bottom: 0; }
.cfg-lbl { font-weight: 700; color: #ced9d4; }
.cfg-lbl small { display: block; font-size: 7.5px; color: #849690; font-weight: 400; margin-top: 1px; }
.cfg-ctrl { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

.seg-select { display: inline-flex; background: #0f1318; border: 1px solid #3f4a59; }
.seg-select button {
  padding: 4px 8px; border: 0; border-right: 1px solid #2b333e;
  background: transparent; color: #93a49e; font-size: 8.5px; font-weight: 700;
}
.seg-select button:last-child { border-right: 0; }
.seg-select button.active { background: var(--sfc-blue); color: #fff; }
.seg-select.green button.active { background: var(--sfc-green); color: #fff; }
.seg-select.amber button.active { background: var(--sfc-amber); color: #191408; }

.retro-input {
  background: #0e1217; color: #edf4f0; border: 1px solid #445162;
  padding: 4px 8px; font-size: 9.5px; outline: none;
}
)MS_UI_4";
        s += R"MS_UI_4B(
/* ---- Hardware micro-FX: stepped, one-shot, no layout properties (see playFx / fxSync) ---- */
.snes-btn:active:not(:disabled), .send-btn:active, .reset-btn:active { transform: translateY(1px); }

/* Cartridges: slot-in with contact-pin glint and latch LED, unseat on unload/swap-out */
[data-fx="slot"]:not(.cart-slot), .cart-slot[data-fx="slot"] .plugged-cart { animation: fx-slot 300ms step-end; }
.cart-slot[data-fx="slot"] .gold-pin { animation: fx-pins 300ms step-end; }
[data-fx="slot"] .led { animation: fx-latch 300ms step-end; }
[data-fx="unseat"]:not(.cart-slot), .cart-slot[data-fx="unseat"] .plugged-cart { animation: fx-unseat 240ms step-end; }
@keyframes fx-slot {
  0% { transform: translateY(-4px); }
  30% { transform: translateY(-2px); }
  50% { transform: translateY(1px); }
  75%, 100% { transform: none; }
}
@keyframes fx-pins {
  0%, 100% { background: #e0b341; }
  50% { background: #fff3c4; }
  75% { background: #61a5ff; }
}
@keyframes fx-latch {
  0%, 50% { background: var(--led-a); }
  30%, 75% { background: #363a42; }
}
@keyframes fx-unseat {
  0% { transform: translateY(-6px); opacity: 0.4; }
  33% { transform: translateY(-4px); opacity: 0.7; }
  66% { transform: translateY(-2px); opacity: 1; }
  100% { transform: none; }
}

/* Memory-card access lamp: green = recall hit, amber = card written or changed */
.mem-bay-well, .mem-mini-well { position: relative; }
.mem-bay-well::after, .mem-mini-well::after {
  content: ''; position: absolute; top: 1px; right: 1px; width: 4px; height: 3px;
  background: #2f3a46; pointer-events: none;
}
[data-fx="mem-read"]::after { animation: fx-mem-read 480ms step-end; }
[data-fx="mem-write"]::after { animation: fx-mem-write 480ms step-end; }
@keyframes fx-mem-read {
  0%, 40%, 80% { background: var(--led-g); }
  20%, 60%, 100% { background: #2f3a46; }
}
@keyframes fx-mem-write {
  0%, 40%, 80% { background: var(--led-a); }
  20%, 60%, 100% { background: #2f3a46; }
}

/* Turbo twin LEDs: lit only while draft tokens are being accepted */
.turbo-bay, .turbo-horiz { position: relative; }
[data-draft]::before, [data-draft]::after {
  content: ''; position: absolute; top: 1px; right: 6px; width: 3px; height: 3px;
  background: var(--led-g); pointer-events: none;
  animation: fx-turbo 1.2s steps(4) infinite alternate;
}
[data-draft]::after { right: 1px; animation-delay: -1.2s; }
@keyframes fx-turbo { from { opacity: 0.3; } to { opacity: 1; } }

/* Live activity: 3-dot scan above the decode bars, training pip in the stage badge */
.spark-wrap, #run-stage-badge { position: relative; }
.spark-wrap[data-live]::after {
  content: ''; position: absolute; top: 2px; right: 2px; width: 15px; height: 3px;
  background:
    linear-gradient(var(--led-g), var(--led-g)) 0 0 / 3px 3px no-repeat,
    repeating-linear-gradient(90deg, #2c4a38 0 3px, #0f1318 3px 6px);
  box-shadow: 0 0 0 2px #0f1318; /* keeps the dots legible over full-height bars */
  animation: fx-scan 0.9s steps(3) infinite;
}
@keyframes fx-scan {
  from { background-position: 0 0, 0 0; }
  to { background-position: 18px 0, 0 0; }
}
#run-stage-badge[data-live]::before {
  content: ''; position: absolute; left: 1px; top: 50%; width: 3px; height: 3px; margin-top: -1px;
  background: var(--led-g);
}
#run-stage-badge[data-live]::before, #g4-state-led[data-live] {
  animation: fx-turbo 1.2s steps(4) infinite alternate;
}

/* Hardware switches: knob travels in 3 steps, segment buttons give a 1px detent */
[data-fx="sw-on"] > span { animation: fx-sw-on 120ms steps(3); }
[data-fx="sw-off"] > span { animation: fx-sw-off 120ms steps(3); }
@keyframes fx-sw-on { from { transform: translateX(-14px); } }
@keyframes fx-sw-off { from { transform: translateX(14px); } }
[data-fx="detent"] { animation: fx-detent 120ms step-end; }
@keyframes fx-detent { 0% { transform: translateY(1px); } 100% { transform: none; } }

/* Confirmation stamp, status glint, LED flash */
[data-fx="stamp"] { animation: fx-stamp 300ms step-end; }
@keyframes fx-stamp {
  0% { transform: translateY(-2px); box-shadow: 0 0 0 2px var(--led-g); }
  40% { transform: translateY(1px); box-shadow: 0 0 0 1px var(--led-g); }
  70%, 100% { transform: none; box-shadow: none; }
}
[data-fx="glint"] { animation: fx-glint 360ms step-end; }
@keyframes fx-glint {
  0%, 66% { box-shadow: inset 0 0 0 1px var(--led-b); }
  33%, 100% { box-shadow: none; }
}
[data-fx="led-flash"] { animation: fx-led-flash 420ms step-end; }
@keyframes fx-led-flash {
  0%, 50% { filter: brightness(0.35); }
  25%, 75% { filter: brightness(1.6); }
  100% { filter: none; }
}

/* Power-on line, tab pip, SFC dot ripple (hover only), modal reveal */
[data-fx="power-on"] { position: relative; }
[data-fx="power-on"]::after {
  content: ''; position: absolute; left: 0; right: 0; top: 50%; height: 2px;
  background: #cfe0d9; pointer-events: none;
  animation: fx-power-on 360ms step-end;
}
@keyframes fx-power-on {
  0% { transform: scaleX(0.04); opacity: 0.9; }
  20% { transform: scaleX(0.4); opacity: 0.8; }
  40% { transform: none; opacity: 0.6; }
  70% { transform: none; opacity: 0.25; }
  100% { opacity: 0; }
}
.hw-tab.active .tab-pip { animation: fx-led-flash 240ms step-end; }
.brand-group:hover .sfc-dot { animation: fx-ripple 240ms step-end; }
.brand-group:hover .sfc-dot:nth-child(2) { animation-delay: 60ms; }
.brand-group:hover .sfc-dot:nth-child(3) { animation-delay: 120ms; }
.brand-group:hover .sfc-dot:nth-child(4) { animation-delay: 180ms; }
@keyframes fx-ripple {
  0% { transform: translateY(-1px); filter: brightness(1.4); }
  50% { transform: none; filter: brightness(1.2); }
  100% { filter: none; }
}
.modal-backdrop.show .modal-box { animation: fx-reveal 180ms steps(3); }
@keyframes fx-reveal { from { transform: translateY(-6px); opacity: 0; } }
.scale-tbl-wrap { overflow-x: auto; max-height: 120px; overflow-y: auto; }
.scale-tbl { width: 100%; border-collapse: collapse; font-size: 7.5px; font-variant-numeric: tabular-nums; }
.scale-tbl th, .scale-tbl td { padding: 2px 4px; border-bottom: 1px solid #242d37; text-align: right; white-space: nowrap; }
.scale-tbl th { color: #8fa19b; font-weight: 700; position: sticky; top: 0; background: #171d24; }
.scale-tbl th:first-child, .scale-tbl td:first-child { text-align: left; color: #cfe0d9; font-weight: 700; }
.scale-tbl td .rng { color: #7e8f89; font-size: 7px; }
)MS_UI_4B";
        s += R"MS_UI_4C(
/* ---- Upgraded Retro Pixel Hardware FX (Console, 2nd Monitor, Living Core, Settings) ---- */
/* Cartridge SLAM Deluxe sheen + sparks */
.cart-slot, .slot-pill, .slot0-bar { position: relative; }
.cart-slot[data-fx="slot"] .plugged-cart { position: relative; overflow: hidden; }
.cart-slot[data-fx="slot"] .plugged-cart::after,
.slot-pill[data-fx="slot"]::after {
  content: ''; position: absolute; top: 0; bottom: 0; left: -45%; width: 42%;
  background: linear-gradient(110deg, transparent 0%, rgba(255, 245, 210, 0.36) 50%, transparent 100%);
  pointer-events: none; animation: fx-sheen 420ms steps(6) 90ms;
}
.cart-slot[data-fx="slot"]::after {
  content: ''; position: absolute; left: 50%; bottom: 4px; width: 3px; height: 3px;
  pointer-events: none; z-index: 6; animation: fx-cart-sparks 420ms steps(5) 90ms;
}
@keyframes fx-sheen { 0% { left: -45%; opacity: 1; } 100% { left: 115%; opacity: 0; } }
@keyframes fx-cart-sparks {
  0% { opacity: 1; box-shadow: -34px 0 #ffd97d, -16px 2px #fff, 0 2px #61a5ff, 18px 2px #39d353, 36px 0 #ffd97d; }
  55% { opacity: 1; box-shadow: -48px -7px #ffd97d, -22px 8px #fff, 0 10px #61a5ff, 24px 8px #39d353, 48px -7px #ff8e42; }
  100% { opacity: 0; box-shadow: -58px -11px #ffd97d, -28px 13px #fff, 0 14px #61a5ff, 30px 13px #39d353, 58px -11px #ff8e42; }
}

/* Stream Cursor upgrade (6x13px crisp stepped emerald) */
.stream-cursor {
  width: 6px; height: 13px; background: #6ee7b7; vertical-align: -2px; margin-left: 2px;
  animation: fx-cur-blink 0.72s steps(2, start) infinite;
}
@keyframes fx-cur-blink { 0% { opacity: 0.95; } 50% { opacity: 0.22; } 100% { opacity: 0.95; } }

/* Brand Logo Easter-Egg (+1UP coin & dot wave) */
.brand-group { position: relative; cursor: pointer; user-select: none; }
.fx-egg-coin {
  position: absolute; top: -10px; left: 18px; font-size: 9.5px; font-weight: 700;
  color: #b86016; text-shadow: 1px 1px 0 #fff; opacity: 0; pointer-events: none; z-index: 25;
}
.brand-group[data-fx="egg"] .fx-egg-coin { animation: fx-egg 680ms steps(5); }
.brand-group[data-fx="egg"] .sfc-dot { animation: fx-dot-jump 320ms steps(3); }
.brand-group[data-fx="egg"] .sfc-dot:nth-child(2) { animation-delay: 55ms; }
.brand-group[data-fx="egg"] .sfc-dot:nth-child(3) { animation-delay: 110ms; }
.brand-group[data-fx="egg"] .sfc-dot:nth-child(4) { animation-delay: 165ms; }
@keyframes fx-egg { 0% { opacity: 1; transform: translateY(6px); } 65% { opacity: 1; transform: translateY(-8px); } 100% { opacity: 0; transform: translateY(-12px); } }
@keyframes fx-dot-jump { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }

/* Topbar Living-Core EKG Heartbeat (compact so 1440px topbar never clips) */
.topbar { gap: 5px; }
.top-pills { gap: 3px; }
.top-pills .sys-pill, .top-pills .demo-btn { padding-left: 5px; padding-right: 5px; }
.hw-tab { padding-left: 8px; padding-right: 8px; }
.fx-ekg-wrap {
  display: inline-block; width: 22px; height: 11px; margin-left: 3px;
  background: #0a0f14; border: 1px solid #22303c; position: relative; overflow: hidden;
  color: #39d353; flex-shrink: 0; vertical-align: middle;
}
.fx-ekg-trace { position: absolute; left: 0; top: 0; width: 44px; height: 11px; animation: fx-ekg 1.8s steps(12) infinite; }
#top-core-pill[data-ekg="off"] .fx-ekg-wrap { color: #ef5350; opacity: 0.45; }
#top-core-pill[data-ekg="off"] .fx-ekg-trace { animation: none; }
#top-core-pill[data-ekg="active"] .fx-ekg-wrap { color: #f2b43b; }
#top-core-pill[data-ekg="active"] .fx-ekg-trace { animation-duration: 0.72s; }
@keyframes fx-ekg { from { transform: translateX(0); } to { transform: translateX(-22px); } }

/* Topbar Mini CHONK Hardware Status Sprite (14x14px) */
.fx-chonk { display: inline-block; width: 13px; height: 13px; flex-shrink: 0; vertical-align: middle; }
.fx-chonk .ch-eo, .fx-chonk .ch-eb, .fx-chonk .ch-eh, .fx-chonk .ch-fx { opacity: 0; }
.fx-chonk[data-mood="idle"] .ch-body { animation: fx-ch-b 2.0s steps(2) infinite; }
.fx-chonk[data-mood="idle"] .ch-eo { opacity: 1; animation: fx-ch-bo 4.2s step-end infinite; }
.fx-chonk[data-mood="idle"] .ch-eb { animation: fx-ch-bs 4.2s step-end infinite; }
.fx-chonk[data-mood="prefill"] .ch-eo { opacity: 1; animation: fx-ch-scan 0.5s steps(3) infinite alternate; }
.fx-chonk[data-mood="think"] .ch-body { animation: fx-ch-bob 0.75s steps(2) infinite; }
.fx-chonk[data-mood="think"] .ch-eo, .fx-chonk[data-mood="think"] .ch-fx { opacity: 1; fill: #ffd97d; }
.fx-chonk[data-mood="decode"] .ch-body { animation: fx-ch-dec 0.35s steps(2) infinite; }
.fx-chonk[data-mood="decode"] .ch-eh { opacity: 1; }
.fx-chonk[data-mood="turbo"] .ch-body { animation: fx-ch-dec 0.24s steps(2) infinite; }
.fx-chonk[data-mood="turbo"] .ch-eh, .fx-chonk[data-mood="turbo"] .ch-fx { opacity: 1; fill: #ff9c4a; }
.fx-chonk[data-mood="train"] .ch-body { animation: fx-ch-bob 0.6s steps(2) infinite; }
.fx-chonk[data-mood="train"] .ch-eo, .fx-chonk[data-mood="train"] .ch-fx { opacity: 1; fill: #61a5ff; }
.fx-chonk[data-mood="hot"] .ch-eo, .fx-chonk[data-mood="hot"] .ch-fx { opacity: 1; fill: #ef5350; }
@keyframes fx-ch-b { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(0.5px); } }
@keyframes fx-ch-bo { 0%, 93%, 100% { opacity: 1; } 94%, 98% { opacity: 0; } }
@keyframes fx-ch-bs { 0%, 93%, 100% { opacity: 0; } 94%, 98% { opacity: 1; } }
@keyframes fx-ch-scan { from { transform: translateX(-1px); } to { transform: translateX(1px); } }
@keyframes fx-ch-bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-0.8px); } }
@keyframes fx-ch-dec { 0%, 100% { transform: translateX(0); } 50% { transform: translateX(0.6px); } }

/* Live Pixel GPU Fan (Console, 2nd Monitor, Living Core) */
.fx-gpu-fan { display: inline-block; width: 13px; height: 13px; flex-shrink: 0; vertical-align: -2px; color: #61a5ff; }
.fx-gpu-fan.warm { color: #f2b43b; }
.fx-gpu-fan.hot { color: #ff6e40; }
.fx-gpu-fan .fan-b { transform-origin: 6.5px 6.5px; }
.fx-gpu-fan.spin .fan-b { animation: fx-fan var(--fan-dur, 0.55s) steps(4) infinite; }
@keyframes fx-fan { from { transform: rotate(0deg); } to { transform: rotate(90deg); } }

/* 2nd Monitor Nitro Sparkline Speedlines (subtle for readability) + Tier Badge + VU Strip */
.spark-wrap { overflow: hidden; }
.spark-wrap[data-tier="turbo"]::before,
.spark-wrap[data-tier="hyper"]::before {
  content: ''; position: absolute; inset: 0; pointer-events: none; z-index: 0;
  background: repeating-linear-gradient(0deg, transparent 0 5px, rgba(57, 211, 83, 0.14) 5px 6px, transparent 6px 13px);
  animation: fx-sline 0.55s steps(6) infinite;
}
.spark-wrap[data-tier="hyper"]::before {
  background: repeating-linear-gradient(0deg, transparent 0 4px, rgba(255, 198, 72, 0.24) 4px 5px, transparent 5px 11px);
  animation-duration: 0.34s;
}
@keyframes fx-sline { from { background-position: 0 0; } to { background-position: -32px 0; } }
.fx-tier-badge {
  display: inline-block; padding: 0 4px; margin-left: 5px; font-size: 7px; font-weight: 700;
  border: 1px solid #2b8a56; background: #142a1e; color: #5bf578; vertical-align: middle;
}
.fx-tier-badge.hyper { border-color: #c9641b; background: #33190a; color: #ffd97d; animation: fx-tier-p 0.55s steps(2) infinite; }
.fx-tier-badge:empty { display: none; }
@keyframes fx-tier-p { 0%, 100% { filter: brightness(1); } 50% { filter: brightness(1.3); } }
.fx-vu-strip { display: flex; gap: 2px; height: 3px; margin-top: 2px; }
.fx-vu-strip i { flex: 1; background: #17202a; display: block; }
.fx-vu-strip i.g { background: #39d353; }
.fx-vu-strip i.a { background: #f2b43b; }
.fx-vu-strip i.r { background: #ff7b29; }

/* Living Core Training Oscilloscope & Chart Scan */
.fx-lc-osc { display: none; align-items: flex-end; gap: 2px; height: 10px; margin-right: 5px; }
.run-crt[data-training] .fx-lc-osc { display: inline-flex; }
.fx-lc-osc i { width: 2px; height: 10px; background: #39d353; transform-origin: bottom; animation: fx-osc 0.65s steps(4) infinite alternate; }
.fx-lc-osc i:nth-child(2) { background: #61a5ff; animation-delay: 0.13s; }
.fx-lc-osc i:nth-child(3) { background: #f2b43b; animation-delay: 0.26s; }
.fx-lc-osc i:nth-child(4) { background: #39d353; animation-delay: 0.39s; }
@keyframes fx-osc { from { transform: scaleY(0.25); } to { transform: scaleY(1); } }
.run-crt[data-training] .chart-box { position: relative; overflow: hidden; }
.run-crt[data-training] .chart-box::after {
  content: ''; position: absolute; top: 16px; bottom: 0; width: 22px; left: -24px; pointer-events: none;
  background: linear-gradient(90deg, transparent, rgba(97, 165, 255, 0.14), transparent);
  animation: fx-chart-scan 2.4s steps(16) infinite;
}
@keyframes fx-chart-scan { from { left: -24px; } to { left: 100%; } }

/* Settings & Living Core EEPROM Write Bar */
.fx-eeprom { display: inline-flex; align-items: center; gap: 5px; margin-left: auto; opacity: 0.55; flex-shrink: 0; }
.fx-eeprom[data-fx="eeprom"] { opacity: 1; }
.fx-eeprom span { font-size: 7px; font-weight: 700; color: #6e7f79; letter-spacing: 0.3px; }
.fx-eeprom-trk { width: 64px; height: 4px; background: #0c1016; border: 1px solid #263344; overflow: hidden; }
.fx-eeprom-fill { width: 0%; height: 100%; background: #f2b43b; }
.fx-eeprom[data-fx="eeprom"] .fx-eeprom-fill { animation: fx-eeprom 540ms steps(6) forwards; }
@keyframes fx-eeprom { 0% { width: 0%; background: #f2b43b; } 78% { width: 100%; background: #f2b43b; } 100% { width: 100%; background: #39d353; } }

/* Mouse-wheel friendly think/tool tails (no forced snap-back when scrolling up) */
.blk-tail { overscroll-behavior: contain; }

/* C1-C4 & F3/F8/F10: 9px floor, structured X-Ray diff, Same-Tab Channel Flip, Cracked Cart, SMPTE NO SIGNAL */
.crt-frame, .crt-screen, .console-right, .m2-rail, .shelf-rack { min-width: 0; }
.ctl-btn, .gpu-mini-row, .ledger-strip, .spill-preview-txt, .snes-btn.lock-btn { font-size: 9px; }
.xray-banner {
  contain: inline-size; min-width: 0; font-size: 9px;
  white-space: normal; overflow: hidden;
}
.xray-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; min-width: 0; }
.xray-sum { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; flex: 1; }
.xray-diff-btn {
  padding: 1px 6px; font-size: 8.5px; font-weight: 700; font-family: var(--mono);
  background: #23180c; border: 1px solid #d99a26; color: #ffd97d; cursor: pointer; flex-shrink: 0;
}
.xray-diff-btn:hover { background: #d99a26; color: #191205; }
.xray-diff-box {
  margin-top: 4px; padding: 5px 7px; background: #10151c; border: 1px solid #354152;
  font-size: 9px; line-height: 1.4; white-space: pre-wrap; word-break: break-word; color: #dce6e2;
}
.xray-diff-box[hidden] { display: none; }
.xray-diff-before { color: #ff9c9c; }
.xray-diff-after { color: #6ef785; }
.tool-pill { gap: 6px; }

/* F3: Cracked Cartridge SVG badge on PREFIX_BUST warn/alert */
.cb-crack-svg { display: inline-block; vertical-align: -2px; margin-right: 3px; }
.cb-pill.trip .cb-crack-svg, .cb-pill.warn .cb-crack-svg { animation: fx-cb-jolt 360ms steps(3); }
@keyframes fx-cb-jolt { 0% { transform: translateX(0); } 33% { transform: translateX(-1px); } 66% { transform: translateX(1px); } 100% { transform: none; } }

/* F8: Same-Tab CRT Channel-Flip Overlay */
.ch-flip-overlay {
  position: fixed; inset: 0; z-index: 250; pointer-events: none;
  background: rgba(8, 12, 18, 0.72);
}
.ch-flip-overlay[hidden] { display: none; }
.ch-flip-noise {
  position: absolute; inset: 0;
  background-image:
    repeating-linear-gradient(0deg, rgba(255,255,255,0.22) 0 2px, rgba(0,0,0,0.42) 2px 4px),
    repeating-linear-gradient(90deg, rgba(160,210,255,0.2) 0 3px, rgba(20,25,35,0.4) 3px 6px);
  animation: fx-ch-noise 150ms steps(2) forwards;
}
.ch-flip-line {
  position: absolute; left: 0; right: 0; top: 50%; height: 2px;
  background: #e6fff2; opacity: 0;
  animation: fx-ch-pline 220ms steps(3) forwards;
}
@keyframes fx-ch-noise { 0% { opacity: 0.9; } 50% { opacity: 0.45; } 100% { opacity: 0.8; } }
@keyframes fx-ch-pline { 0% { transform: scaleX(0.08); opacity: 1; } 50% { transform: scaleX(1); opacity: 0.85; } 100% { transform: scaleX(1); opacity: 0; } }

/* F10: SMPTE NO SIGNAL on Core Bay when Engine offline + cleanly fading reconnect line */
.core-bay { position: relative; overflow: hidden; }
.core-smpte-overlay {
  position: absolute; inset: 0; z-index: 12; display: flex; flex-direction: column; pointer-events: none;
}
.core-smpte-overlay[hidden] { display: none; }
.core-smpte-overlay .smpte-top { flex: 3; display: grid; grid-template-columns: repeat(7, 1fr); }
.core-smpte-overlay .smpte-bot { flex: 1; display: grid; grid-template-columns: repeat(7, 1fr); }
.core-smpte-overlay .smpte-badge {
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  background: #0d1015; border: 2px solid #ef5350; color: #ff9c9c;
  padding: 2px 8px; font-size: 9.5px; font-weight: 700; letter-spacing: 0.7px;
}
.core-bay.is-reconnected::after {
  content: ''; position: absolute; left: 0; right: 0; top: 50%; height: 2px;
  background: #d8ffea; opacity: 0; pointer-events: none; z-index: 15;
  animation: fx-ch-pline 360ms steps(4) forwards;
}

body.no-pixel-fx *, body.no-pixel-fx *::before, body.no-pixel-fx *::after {
  animation: none !important; transition: none !important;
}

@media (prefers-reduced-motion: reduce) {
  body:not(.pixel-fx-force) *, body:not(.pixel-fx-force) *::before, body:not(.pixel-fx-force) *::after {
    animation: none !important; transition: none !important;
  }
}
)MS_UI_4C";
        s += R"MS_UI_5(.retro-input:focus { border-color: var(--sfc-blue); }

.retro-slider {
  -webkit-appearance: none; appearance: none;
  width: 140px; height: 8px; background: #0e1217; border: 1px solid #445162; outline: none;
}
.retro-slider::-webkit-slider-thumb {
  -webkit-appearance: none; appearance: none;
  width: 12px; height: 16px; background: #dfddd4;
  border-top: 2px solid #fff; border-left: 2px solid #fff;
  border-right: 2px solid #666; border-bottom: 2px solid #666;
  cursor: pointer;
}

.toggle-sw {
  display: inline-flex; align-items: center; gap: 6px;
  background: transparent; border: 0; color: #dce7e2; font-size: 8.5px; font-weight: 700;
}
.tsw-track {
  width: 34px; height: 15px; background: #101419; border: 1px solid #4f5b6b;
  padding: 2px; display: flex; align-items: center; justify-content: flex-start;
}
.tsw-track.on { background: #193b28; border-color: #39d353; justify-content: flex-end; }
.tsw-knob { width: 13px; height: 9px; background: #9da6b0; border-top: 1px solid #fff; }
.tsw-track.on .tsw-knob { background: #39d353; border-top-color: #a9ffba; }

.ro-chip {
  padding: 3px 7px; background: #12171e; border: 1px solid #354150;
  font-size: 8.5px; color: #c8d6d0;
}
.ro-chip b { color: #79b8ff; }

.snippet-tabs { display: flex; gap: 4px; margin-bottom: 4px; }
.sn-tab {
  padding: 3px 8px; font-size: 8.5px; font-weight: 700;
  background: #1b222b; color: #9ab0a9; border: 1px solid #354252;
}
.sn-tab.active { background: var(--sfc-blue); color: #fff; border-color: #6699e6; }
pre.snippet {
  background: #0d1116; border: 1px solid #2e3845;
  padding: 7px 10px; font-size: 9px; line-height: 1.4; color: #dce7e2;
  white-space: pre-wrap; word-break: break-all; flex: 1;
}

.health-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }

/* Modal for Colab Δ_t-Bundle */
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(10,12,16,.72);
  display: none; place-items: center; z-index: 50;
}
.modal-backdrop.show { display: grid; }
.modal-box {
  width: 660px; padding: 10px;
}
.modal-well {
  padding: 12px 14px; color: var(--crt-text); display: flex; flex-direction: column; gap: 10px;
}

.sys-pill.warn { color: #f2c14e; border-color: #9e6e12; background: #2d220e; }
.sys-pill.err  { color: #ff9c9c; border-color: #a63232; background: #2e1515; }
.sys-pill.demo { color: #f2c14e; border-color: #c98c1c; background: #36250f; cursor: pointer; }
.demo-btn {
  font-size: 9px; font-weight: 700; padding: 4px 7px;
  background: #23272f; color: #cfd8d4; border: 1px solid #4f5866;
  display: inline-flex; align-items: center; gap: 4px; white-space: nowrap;
}
.demo-btn:hover { background: #323844; color: #fff; }
.demo-btn.on { background: #36250f; color: #f7c95e; border-color: #d99a26; }
.cb-pill.warn { background: #33240d; color: #f7c95e; border-color: #c98c1c; }
.empty-crt {
  margin: auto; text-align: center; max-width: 520px; padding: 20px;
  border: 1px dashed #3a4654; background: #181d24; color: #9ab0a9; line-height: 1.55;
}
.empty-crt h3 { color: #e6ece9; font-size: 13px; margin-bottom: 6px; letter-spacing: 0.4px; }
.empty-crt .sub { font-size: 9.5px; color: #849690; margin-top: 8px; }
.send-btn.stop {
  background: #444a55; border-top-color: #7c8492; border-left-color: #7c8492;
  border-right-color: #1c1f25; border-bottom-color: #1c1f25;
}
.chat-opts {
  display: flex; align-items: center; gap: 5px; flex-shrink: 0;
}
.chat-pill {
  display: inline-flex; align-items: center; gap: 4px;
  height: 28px; padding: 0 7px;
  background: #101419; color: #e6ece9;
  border-top: 2px solid #090b0e; border-left: 2px solid #090b0e;
  border-right: 1px solid #3f4b5a; border-bottom: 1px solid #3f4b5a;
  font-size: 9px; font-weight: 700; white-space: nowrap;
}
.chat-pill:focus-within { border-color: var(--sfc-blue); }
.chat-pill .cp-lbl {
  font-size: 7.5px; font-weight: 700; color: #8ea39b; letter-spacing: 0.35px;
  user-select: none;
}
.chat-pill select, .chat-pill input {
  flex: 0 0 auto; background: transparent; color: #edf4f0; border: 0; outline: none;
  padding: 0; margin: 0; font-size: 9.5px; font-weight: 700; font-family: var(--mono);
  height: 100%; line-height: 24px; color-scheme: dark;
}
.chat-pill select { cursor: pointer; padding-right: 2px; }
.chat-pill select option { background: #141920; color: #edf4f0; }
.chat-pill input#chat-think-budget { width: 42px; text-align: right; color: #f2c14e; }
.chat-pill input#chat-think-budget::placeholder { color: #79b8ff; font-size: 11px; }
.chat-pill input#chat-temp { width: 34px; text-align: right; color: #6ee7b7; }
/* Sprint C: CRT Live Intervention, PREFIX_BUST X-Ray, GPU Silicon & Daily Ledger */
.ctl-strip { display: inline-flex; align-items: center; gap: 4px; flex-shrink: 0; }
.ctl-btn {
  font-size: 7.5px; font-weight: 700; padding: 2px 6px; letter-spacing: 0.2px;
  border: 1px solid #593333; background: #2c1616; color: #ff9c9c;
  cursor: pointer; white-space: nowrap; font-family: var(--mono);
}
.ctl-btn.think { border-color: #7d5c1a; background: #2c2210; color: #f7c95e; }
.ctl-btn:hover:not(:disabled) { filter: brightness(1.18); }
.ctl-btn:disabled { opacity: 0.36; cursor: not-allowed; filter: grayscale(0.5); }
.xray-banner {
  display: none; padding: 3px 9px; font-size: 8px; font-weight: 700;
  font-family: var(--mono); color: #ffd4d4; background: #3b1717;
  border-bottom: 1px solid #963333; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; flex-shrink: 0;
}
.xray-banner.warn { background: #38270f; border-bottom-color: #b8821d; color: #f7c95e; }
.xray-banner.show { display: block; }
/* Multi-batch B=4 slot lanes + aggregate throughput + queue strip */
.mb-strip {
  display: flex; flex-direction: column; gap: 4px;
  padding: 5px 8px; background: #13181e; border-bottom: 1px solid #2d3642;
  font-family: var(--mono); color: #dce6e2; flex-shrink: 0;
}
.mb-strip[hidden] { display: none; }
.mb-strip-m2 { padding: 6px 10px; }
.mb-bar {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 8px; font-weight: 700; color: #94a59f; white-space: nowrap;
}
.mb-bar-l, .mb-bar-r { display: flex; align-items: center; gap: 8px; min-width: 0; }
.mb-agg { color: #39d353; }
.mb-agg.pf { color: #e2b857; }
.mb-q-cnt { color: #94a59f; }
.mb-q-cnt.has-q { color: #79b8ff; }
.mb-lanes {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 4px;
}
.mb-lanes.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.mb-lanes.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.mb-lane {
  display: flex; flex-direction: column; gap: 2px; min-width: 0;
  padding: 3px 6px; background: #191f26; border: 1px solid #2d3642;
  border-left: 2px solid #3c4654; text-align: left; color: #dce6e2;
  font-family: var(--mono); font-size: 7.5px; line-height: 1.25;
}
.mb-lane.active { cursor: pointer; }
.mb-lane.active:hover { border-color: #5b7188; }
.mb-lane.sel { border-color: #79b8ff; background: #1a2431; }
.mb-lane.ph-prefill { border-left-color: #e2b857; }
.mb-lane.ph-think { border-left-color: #d99a26; }
.mb-lane.ph-answer { border-left-color: #39d353; }
.mb-lane.ph-tool, .mb-lane.ph-admit { border-left-color: #2e5ea8; }
.mb-lane.idle { color: #6e7f79; background: #151a20; }
.mb-l-top {
  display: flex; justify-content: space-between; align-items: center; gap: 4px;
  font-weight: 700; white-space: nowrap;
}
.mb-l-id { color: #dce6e2; }
.mb-lane.idle .mb-l-id { color: #6e7f79; }
.mb-l-ph { font-size: 7px; padding: 0 3px; border: 1px solid #354251; color: #849690; }
.mb-l-ph.prefill { border-color: #7d5c1a; color: #e2b857; background: #261f10; }
.mb-l-ph.think { border-color: #7d5c1a; color: #f2c14e; background: #261e10; }
.mb-l-ph.answer { border-color: #2b8a56; color: #39d353; background: #14281d; }
.mb-l-ph.tool, .mb-l-ph.admit { border-color: #2e5ea8; color: #8ab4f8; background: #162336; }
.mb-l-mid {
  display: flex; justify-content: space-between; align-items: center; gap: 4px;
  white-space: nowrap; overflow: hidden;
}
.mb-l-sess { color: #8ab4f8; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.mb-l-eff { color: #94a59f; font-size: 7px; flex-shrink: 0; }
.mb-l-tps { color: #f0f5f2; font-weight: 700; flex-shrink: 0; }
.mb-pbar {
  height: 3px; background: #0f1318; border: 1px solid #26303c; overflow: hidden;
}
.mb-pfill { height: 100%; background: #2e5ea8; }
.mb-pfill.prefill { background: #e2b857; }
.mb-pfill.done { background: #2b8a56; }
.mb-l-bot {
  display: flex; justify-content: space-between; gap: 4px;
  color: #94a59f; font-size: 7px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.mb-queue {
  display: flex; flex-wrap: wrap; align-items: center; gap: 4px;
  padding-top: 3px; border-top: 1px solid #232b35; font-size: 7.5px;
}
.mb-q-lbl { font-weight: 700; color: #79b8ff; margin-right: 2px; white-space: nowrap; }
.mb-q-item {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 1px 5px; background: #191f26; border: 1px solid #2d3642;
  border-left: 2px solid #2e5ea8; color: #dce6e2; white-space: nowrap;
}
.mb-q-item .pos { color: #79b8ff; font-weight: 700; }
.mb-q-item .eff { color: #e2b857; }
.mb-q-item .dim { color: #849690; }
@media (max-width: 980px) { .mb-lanes { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.gpu-mini-row {
  display: flex; align-items: center; gap: 5px; margin-top: 2px;
  font-size: 7.2px; font-family: var(--mono); color: #b7c8c2; white-space: nowrap;
  overflow: hidden;
}
.gpu-led-bar {
  display: inline-grid; grid-template-columns: repeat(10, 4px); gap: 1px;
  background: #0c0f13; border: 1px solid #35414d; padding: 1px; flex-shrink: 0;
}
.gpu-led-bar i { display: block; height: 5px; background: #1e242c; }
.gpu-led-bar i.g { background: #39d353; }
.gpu-led-bar i.a { background: #f2a93b; }
.gpu-led-bar i.r { background: #e84b4b; }
.ledger-strip {
  display: flex; align-items: center; gap: 8px; padding: 2px 8px;
  background: #10141a; border-top: 1px solid #2b3540;
  font-size: 7.2px; font-family: var(--mono); color: #a7b8b2;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex-shrink: 0;
}
.ledger-strip b.lk { color: #f2c14e; letter-spacing: 0.3px; }
.ledger-pill {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 0 5px; background: #182028; border: 1px solid #2f3b48; color: #d6e4df;
}
.cfg-live-sel {
  background: #101419; color: #e6ece9; border: 1px solid #3c4755;
  padding: 2px 5px; font-size: 8px; font-family: var(--mono);
}
.spill-preview-txt {
  font-size: 7.1px; font-family: var(--mono); color: #b9cac4;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.snes-btn.lock-btn { background: #332110; color: #f7c95e; border-color: #9e6f1e; padding: 2px 7px; font-size: 7.5px; }
.snes-btn.lock-btn.locked { background: #361919; color: #ff9c9c; border-color: #8f3232; cursor: not-allowed; }
.tele-rail .t-card { padding: 5px 7px; gap: 3px; }
.tele-rail .kv-grid { gap: 2px 6px; }
</style>
</head>
<body>
<div class="app">
  <!-- UNIFIED SNES HARDWARE TOP NAVIGATION BAR -->
  <header class="topbar bevel-out">
    <div class="brand-group">
      <svg class="px" width="28" height="24" viewBox="0 0 13 11" aria-hidden="true">
        <rect x="0" y="2" width="13" height="9" fill="#23252a"/>
        <rect x="1" y="3" width="11" height="7" fill="#dfddd4"/>
        <rect x="2" y="1" width="9" height="4" fill="#2e5ea8"/>
        <rect x="3" y="2" width="7" height="2" fill="#f2f0e8"/>
        <rect x="2" y="7" width="3" height="2" fill="#c63737"/>
        <rect x="6" y="7" width="2" height="1" fill="#2b8a56"/>
        <rect x="9" y="7" width="2" height="1" fill="#d99a26"/>
        <rect x="4" y="5" width="5" height="1" fill="#14161a"/>
      </svg>
      <div>
        <div class="brand-title">MEGASLOT-95B</div>
      </div>
      <div class="sfc-dots" aria-hidden="true">
        <span class="sfc-dot" style="background:var(--sfc-blue)"></span>
        <span class="sfc-dot" style="background:var(--sfc-red)"></span>
        <span class="sfc-dot" style="background:var(--sfc-green)"></span>
        <span class="sfc-dot" style="background:var(--sfc-amber)"></span>
      </div>
    </div>

    <nav class="tab-rail" role="tablist" aria-label="MegaSlot views">
      <button class="hw-tab active" data-tab="console" onclick="setTab('console')">
        <span class="tab-pip"></span>CONSOLE
      </button>
      <a class="hw-tab studio-link" id="top-studio-link" href="http://127.0.0.1:4482" title="Run start_megaslot.ps1 to enable Studio Chat">
        <span class="led" id="top-studio-led"></span><span id="top-studio-txt">STUDIO CHAT</span>
      </a>
      <button class="hw-tab" data-tab="monitor2" onclick="setTab('monitor2')">
        <span class="tab-pip"></span>2ND MONITOR
      </button>
      <button class="hw-tab" data-tab="living" onclick="setTab('living')">
        <span class="tab-pip"></span>LIVING CORE
      </button>
      <button class="hw-tab" data-tab="settings" onclick="setTab('settings')">
        <span class="tab-pip"></span>SETTINGS
      </button>
    </nav>

    <div class="top-pills">
      <span class="sys-pill" id="top-core-pill"><span class="led" id="top-core-led"></span><span id="top-core-txt">CORE: CONNECTING</span></span>
      <span class="sys-pill" id="top-vram-pill">— / — GiB</span>
      <span class="sys-pill" id="top-gen-pill"><span class="led" id="top-gen-led"></span><span id="top-gen-txt">IDLE</span></span>
      <button class="demo-btn" id="btn-scale-toggle" onclick="cycleUiScale()" title="Cycle UI Scale (AUTO / 100% / 115% / 125% / 135% / 150%)">AUTO 100%</button>
      <button class="demo-btn" id="btn-demo-toggle" onclick="toggleDemoMode()" title="Toggle Demo Preview vs 100% live engine telemetry">DEMO PREVIEW</button>
    </div>
  </header>

  <!-- ================================================================
       TAB 1: CONSOLE (DEFAULT SNES STUDIO DESK)
       ================================================================ -->
  <section class="view console-view active" id="view-console">
    <!-- Left Wood Shelf -->
    <aside class="shelf-rack">
      <div class="shelf-head">
        <span>CARTRIDGE SHELF</span>
        <span class="sub">128M POOL · 0µs</span>
      </div>
      <div class="shelf-bay" id="shelf-list"></div>

      <div class="shelf-head">
        <span>MEM-CARD V2.5</span>
        <span class="sub">0 MiB · 10-30ms CPU</span>
      </div>
      <div class="shelf-bay">
        <div class="mem-shelf-list" id="mem-shelf-list"></div>
        <div class="wood-ledge"><div class="ledge-bracket"></div><div class="ledge-bracket"></div></div>
      </div>

      <div class="shelf-head">
        <span>TURBO LAGER (.clm)</span>
        <span class="sub">AUTO-MATCH</span>
      </div>
      <div class="steel-bay" id="turbo-lager-list"></div>
    </aside>

    <!-- Right Console Deck + Telemetry + CRT Monitor -->
    <div class="console-right">
      <section class="console-deck bevel-out">
        <!-- Core Bay with PWR ON & DECENSOR Hardware Switches -->
        <div class="deck-section">
          <div class="deck-label">
            <span>CORE BAY · SWITCHES</span>
            <span style="color:#2b8a56;display:flex;align-items:center;gap:4px"><span class="led g" id="core-led"></span><span id="core-residency-lbl">—</span></span>
          </div>
          <div class="core-bay bevel-in">
            <div class="core-top">
              <svg class="px" width="34" height="34" viewBox="0 0 12 12">
                <rect x="0" y="0" width="12" height="12" fill="#3a3d45"/>
                <rect x="1" y="1" width="10" height="10" fill="#181b20"/>
                <rect x="2" y="2" width="8" height="6" fill="#2e5ea8"/>
                <rect x="3" y="3" width="6" height="4" fill="#172f56"/>
                <rect x="4" y="4" width="1" height="2" fill="#79b8ff"/>
                <rect x="6" y="4" width="2" height="1" fill="#39d353"/>
                <rect x="6" y="6" width="1" height="1" fill="#f2a93b"/>
                <rect x="2" y="9" width="2" height="2" fill="#e0b341"/>
                <rect x="5" y="9" width="2" height="2" fill="#e0b341"/>
                <rect x="8" y="9" width="2" height="2" fill="#e0b341"/>
              </svg>
              <div>
                <div class="core-name" id="core-model-name">connecting...</div>
                <div class="core-sub" id="core-model-sub">—</div>
                <div class="core-sub g" id="core-model-detail">Waiting for /health</div>
              </div>
            </div>
            <div class="hw-switches">
              <div class="pwr-row">
                <button class="pwr-btn" onclick="togglePwr()">
                  <span class="led g" id="pwr-led"></span>
                  <span id="pwr-lbl">PWR ON</span>
                  <span class="switch-track" id="pwr-track"><span class="switch-knob"></span></span>
                </button>
                <div class="vents" aria-hidden="true">
                  <div class="vent"></div><div class="vent"></div><div class="vent"></div><div class="vent"></div>
                </div>
                <button class="reset-btn" onclick="toast('Soft-reset skipped: Core stays warm in VRAM')">RST</button>
              </div>
)MS_UI_5";
        s += R"MS_UI_6(              <div class="dip-row" id="decensor-dip-row" onclick="toggleDecensorMain()" title="Runtime Steering DIP-Switch (0 Core weight edits · 240 KiB · 0 Cartridge slots used)">
                <button class="dip-btn" id="decensor-main-btn" type="button">
                  <span class="led" id="dec-led"></span>
                  <span id="dec-lbl">DECENSOR</span>
                  <span class="switch-track off" id="dec-track"><span class="switch-knob"></span></span>
                </button>
                <span class="dip-chip" id="dec-meta">OFF · BASE</span>
              </div>
            </div>
            <div>
              <div class="vram-meta"><span>VRAM TOTAL</span><span id="core-vram-txt">— / — GiB</span></div>
              <div class="seg-bar" id="vram-seg"></div>
              <div class="vram-meta" style="font-size:7.5px;color:#8e9b97"><span id="core-vram-left">—</span><span id="core-vram-right">—</span></div>
            </div>
          </div>
        </div>

        <!-- 3-Slot Architecture Well (Slot 0 OPSDC + Slot 1/2 Gold-Pin Bays) -->
        <div class="deck-section">
          <div class="deck-label">
            <span>CARTRIDGE SLOTS (0 / 1 / 2)</span>
            <span style="color:#2b8a56">128M HOT-POOL · 0µs · MAX 1 LOOPER</span>
          </div>
          <div class="slots-well bevel-in" id="console-slots"></div>
        </div>

        <!-- MemCard V2.5 Bay -->
        <div class="deck-section">
          <div class="deck-label"><span>MEM-CARD V2.5</span><span>0 MiB</span></div>
          <div class="mem-bay-well bevel-in" id="console-mems"></div>
        </div>

        <!-- Turbo Bay -->
        <div class="deck-section">
          <div class="deck-label">
            <span>TURBO BAY</span>
            <span style="display:flex;align-items:center;gap:4px;color:#9a6209"><span class="led a"></span>FUSED DRAFT · A/B</span>
          </div>
          <div class="turbo-bay bevel-in">
            <div class="turbo-top">
              <div>
                <div class="turbo-title" id="turbo-title-txt">FastMTP + EVICT</div>
                <div class="turbo-chip-tag" id="mounted-clm">CHIP: megaslot-cpp.clm</div>
              </div>
              <svg class="px" width="24" height="24" viewBox="0 0 10 10">
                <rect x="0" y="1" width="1" height="2" fill="#e0b341"/><rect x="0" y="4" width="1" height="2" fill="#e0b341"/><rect x="0" y="7" width="1" height="2" fill="#e0b341"/>
                <rect x="9" y="1" width="1" height="2" fill="#e0b341"/><rect x="9" y="4" width="1" height="2" fill="#e0b341"/><rect x="9" y="7" width="1" height="2" fill="#e0b341"/>
                <rect x="1" y="0" width="8" height="10" fill="#2b2e35"/><rect x="2" y="1" width="6" height="8" fill="#1b1d22"/>
                <rect x="5" y="2" width="2" height="2" fill="#f2a93b"/><rect x="4" y="4" width="2" height="1" fill="#f2a93b"/><rect x="3" y="5" width="3" height="1" fill="#f2a93b"/><rect x="4" y="6" width="1" height="2" fill="#f2a93b"/>
              </svg>
            </div>
            <div>
              <div class="speedo-row">
                <span class="speedo-num" id="speed-num">0.0</span>
                <span class="speedo-unit" id="speed-unit">tok/s · PEAK 0.0</span>
              </div>
              <div class="seg-speed" id="speed-seg"></div>
            </div>
            <div class="speedo-stats">
              <span id="turbo-breakdown">MTP — · .clm —</span>
              <span id="acc-txt" class="a" style="font-weight:700">ACCEPT 77.3%</span>
            </div>
          </div>
        </div>
      </section>

      <!-- Live Telemetry Bridge -->
      <section class="tele-deck bevel-out">
        <div class="tele-mod">
          <div class="tm-k"><span>PREFILL LIVE</span><span class="a" id="tm-prefill-state">PREFIX: —</span></div>
          <div class="tm-v" id="tm-prefill-main"><span class="b">— tok/s</span> · TTFT —</div>
          <div class="tm-s" id="tm-prefill-sub">Prompt — · Prefix Hit —</div>
        </div>
        <div class="tele-mod">
          <div class="tm-k"><span>TOKEN USE LIVE</span><span id="tm-ctx-pct">0.0% CTX</span></div>
          <div class="tm-v" id="tm-tok-main">Think <span class="a">0t</span> · Ans <span class="g">0t</span></div>
          <div class="tm-s" id="tm-tok-sub">Context: 0 / —</div>
        </div>
        <div class="tele-mod">
          <div class="tm-k"><span>SPEC &amp; CACHE LIVE</span><span id="tm-dec-state" class="muted">● IDLE</span></div>
          <div class="tm-v"><span class="g" id="tele-acc">Accept —</span></div>
          <div class="tm-s" id="tele-spec-sub">Drafter — · Mean k — · Steps 0</div>
        </div>
        <div class="tele-mod">
          <div class="tm-k"><span>MEMORY / VRAM LIVE</span><span id="tm-mem-tag">PREFIX RING</span></div>
          <div class="tm-v" id="tm-vram-main">— / — GiB</div>
          <div class="tm-s" id="tm-vram-sub">Waiting for /api/stats</div>
        </div>
        <div class="tele-mod gpu-tile" id="gpu-tile-1">
          <div class="tm-k"><span>GPU SILICON LIVE</span><span id="gpu-src-1" class="tag-pill off">DUTY</span></div>
          <div class="tm-v gpu-main off" id="gpu-main-1">DUTY 0%</div>
          <div class="tm-s" id="gpu-sub-1" title="No HW sensor (auto-started via start_megaslot.ps1)">No HW sensor (auto-started via start_megaslot.ps1)</div>
          <div class="gpu-mini-row" style="margin-top:2px;flex-shrink:0"><span class="gpu-led-bar gpu-led-wide" id="gpu-led-1"></span></div>
        </div>
      </section>

      <!-- Dark CRT Pi Monitor -->
      <section class="crt-frame bevel-out">
        <div class="crt-screen">
          <div class="crt-toolbar">
            <div class="crt-title">
              <span class="led g"></span>
              <span id="crt-title-txt">LIVE MONITOR · READY · WAITING FOR SESSION</span>
            </div>
            <div class="cb-strip" aria-label="pi drift circuit breakers">
              <button class="cb-pill" data-cb="PREFIX_BUST" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>PREFIX_BUST OK</button>
              <button class="cb-pill" data-cb="CTX_ROT" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>CTX_ROT OK</button>
              <button class="cb-pill" data-cb="MTP_COLLAPSE" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>MTP_COLLAPSE OK</button>
              <button class="cb-pill" data-cb="LOOP_WARN" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>LOOP_WARN OK</button>
            </div>
            <div class="ctl-strip" aria-label="live turn intervention">
              <button class="ctl-btn" id="btn-abort-1" onclick="sendActiveCtl('abort')" disabled title="Abort active turn cleanly">✂ ABORT</button>
              <button class="ctl-btn think" id="btn-closethink-1" onclick="sendActiveCtl('close-think')" disabled title="Force close [THINK] immediately">⚡ FORCE &lt;/THINK&gt;</button>
              <button class="ctl-btn autoscroll-btn on" id="btn-autoscroll-1" onclick="toggleAutoScroll()" title="Toggle global CRT auto-scroll">↓ AUTO: ON</button>
            </div>
            <div class="mode-toggle">
              <button id="btn-mon" class="active" onclick="setMode('monitor')"><span class="led g"></span>LIVE MONITOR (pi)</button>
              <button id="btn-chat" onclick="setMode('chat')">CHAT</button>
            </div>
          </div>
          <div class="xray-banner" id="xray-banner-1"></div>
          <div class="mb-strip" id="mb-strip-1" hidden></div>

          <div class="session-log" id="session-log">
            <div class="empty-crt">
              <h3>Waiting for a session</h3>
            </div>
          </div>
          <div class="composer" id="composer">
            <div class="chat-opts">
              <label class="chat-pill" title="reasoning_effort">
                <span class="cp-lbl">EFFORT</span>
                <select id="chat-effort" title="reasoning_effort">
                  <option value="">DEF</option>
                  <option value="none">NONE</option>
                  <option value="low">LOW</option>
                  <option value="high">HIGH</option>
                  <option value="max">MAX</option>
                  <option value="persistent">PERSIST</option>
                </select>
              </label>
              <label class="chat-pill" title="thinking_budget (empty / -1 = unlimited)">
                <span class="cp-lbl">BUDGET</span>
                <input id="chat-think-budget" type="number" min="-1" max="16384" placeholder="∞" title="thinking_budget (empty / -1 = unlimited)">
              </label>
              <label class="chat-pill" title="temperature (0.0 – 2.0)">
                <span class="cp-lbl">TEMP</span>
                <input id="chat-temp" type="number" step="0.05" min="0" max="2" value="0.0" title="temperature">
              </label>
            </div>
            <input id="prompt-input" type="text" placeholder="Message MEGASLOT-95B via /v1/chat/completions... (Enter)" onkeydown="if(event.key==='Enter')sendChatMessage('prompt-input')">
            <button class="send-btn" id="btn-chat-send" onclick="sendChatMessage('prompt-input')">SEND ▶</button>
            <button class="send-btn stop" id="btn-chat-stop" style="display:none" onclick="stopChatStream()">■ STOP</button>
          </div>
          <div class="ledger-strip" id="ledger-strip-1"><b class="lk">TODAY'S SAVINGS</b><span>No completed turns yet</span></div>
        </div>
        <div class="status-strip">
          <span id="status-msg" class="toast">Connecting…</span>
        </div>
      </section>
    </div>
  </section>

  <!-- ================================================================
       TAB 2: 2ND MONITOR (DEDICATED PI OBSERVABILITY COCKPIT — A4)
       ================================================================ -->
  <section class="view m2-view" id="view-monitor2">
    <!-- Ultra-Compact Horizontal SNES Hardware Deck -->
    <div class="m2-deck bevel-out">
      <div class="mini-bay bevel-in">
        <div class="mb-hd"><span>CORE</span><span style="display:flex;align-items:center;gap:3px"><span id="m2-opsdc-pill" class="m2-opsdc-pill">S0 α1.0</span><span id="m2-dec-pill" class="m2-dec-pill" style="display:none">DEC</span><span class="g">100%</span></span></div>
        <div>
          <div class="mb-title" id="m2-core-name">connecting...</div>
          <div class="mb-sub" id="m2-core-sub">—</div>
        </div>
        <div class="mini-seg" id="m2-vram-seg"></div>
      </div>

      <div class="slots-horiz bevel-in" id="m2-slots"></div>

      <div class="mem-mini-well bevel-in" id="m2-mem-mini">
        <div class="mm-row"><span>MEM-1</span><b>—</b></div>
        <div class="mm-row"><span>MEM-2</span><b>—</b></div>
        <div style="display:flex;justify-content:space-between;font-size:7px;color:#8f9ea8;padding:0 2px">
          <span>MEMCARD V2.5 CPU</span><span>0M</span>
        </div>
      </div>

      <div class="turbo-horiz bevel-in">
        <div class="th-top">
          <span style="font-size:7.5px;color:#a7b4af;font-weight:700" id="m2-drafter-name">—</span>
          <span class="th-name" id="m2-top-clm">—</span>
        </div>
        <div style="display:flex;align-items:baseline;justify-content:space-between">
          <span class="th-spd" id="m2-top-spd">296.8</span>
          <span class="th-unit" id="m2-top-unit">tok/s · PEAK 0.0</span>
        </div>
        <div class="th-bot">
          <span id="m2-top-acc">ACCEPT —</span>
          <span>EVICT k=4</span>
        </div>
      </div>
    </div>

    <!-- Slim Left Wood Shelf Rail -->
    <aside class="m2-rail">
      <div class="sr-hd"><span>SLOT 2 POOL</span><span>128M·0µs</span></div>
      <div class="sr-bay" id="m2-rail-carts"></div>

      <div class="sr-hd"><span>MEM-CARD V2.5</span><span>0 MiB</span></div>
      <div class="sr-bay" id="m2-rail-mems"></div>

      <div class="sr-hd"><span>.clm TURBO CHIPS</span><span>MATCH</span></div>
      <div class="sr-steel" id="m2-rail-clms"></div>
    </aside>

    <!-- Massive ~70% Dark Cockpit -->
    <div class="cockpit-frame bevel-out">
      <div class="cockpit-crt">
        <div class="crt-toolbar">
          <div class="crt-title">
            <span class="led g"></span>
            <span id="m2-title-txt">Waiting for a session</span>
          </div>
            <div class="cb-strip" aria-label="pi drift circuit breakers">
              <button class="cb-pill" data-cb="PREFIX_BUST" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>PREFIX_BUST OK</button>
              <button class="cb-pill" data-cb="CTX_ROT" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>CTX_ROT OK</button>
              <button class="cb-pill" data-cb="MTP_COLLAPSE" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>MTP_COLLAPSE OK</button>
)MS_UI_6";
        s += R"MS_UI_7(              <button class="cb-pill" data-cb="LOOP_WARN" onclick="toggleCircuitBreaker(this)"><span class="led g"></span>LOOP_WARN OK</button>
            </div>
          <div class="ctl-strip" aria-label="live turn intervention">
            <button class="ctl-btn" id="btn-abort-2" onclick="sendActiveCtl('abort')" disabled title="Abort active turn cleanly">✂ ABORT</button>
            <button class="ctl-btn think" id="btn-closethink-2" onclick="sendActiveCtl('close-think')" disabled title="Force close [THINK] immediately">⚡ FORCE &lt;/THINK&gt;</button>
            <button class="ctl-btn autoscroll-btn on" id="btn-autoscroll-2" onclick="toggleAutoScroll()" title="Toggle global CRT auto-scroll">↓ AUTO: ON</button>
          </div>
          <div class="mode-toggle">
            <button id="m2-btn-mon" class="active" onclick="setM2Mode('monitor')"><span class="led g"></span>LIVE MONITOR (pi)</button>
            <button id="m2-btn-chat" onclick="setM2Mode('chat')">CHAT</button>
          </div>
        </div>
        <div class="xray-banner" id="xray-banner-2"></div>
        <div class="mb-strip mb-strip-m2" id="mb-strip-2" hidden></div>

        <div class="cp-split">
          <!-- Left (~64%): Full-Height Live Pi Stream -->
          <div class="pi-stream" id="m2-pi-stream">
            <div class="empty-crt">
              <h3>Waiting for a session</h3>
            </div>
          </div>

          <!-- Right (~36%): Telemetry & Auto-Router Rail -->
          <aside class="tele-rail">
            <div class="t-card">
              <div class="t-hd"><span>DECODE &amp; TURBO LIVE · 32-BAR</span><span id="m2-rail-state" class="muted">● IDLE</span></div>
              <div style="display:flex;justify-content:space-between;align-items:baseline">
                <span class="t-big" id="rail-spd">— <span style="font-size:9.5px;color:#93a39d">tok/s</span></span>
                <span style="font-size:8.5px;color:#a7b6b0">PEAK <b class="a" id="m2-rail-peak">0.0</b></span>
              </div>
              <div class="spark-wrap" id="sparkline"></div>
              <div class="kv-grid">
                <div class="kv-item"><span class="kv-k">TURBO ACCEPT</span><span class="kv-v a" id="rail-acc">—</span></div>
                <div class="kv-item"><span class="kv-k">SPECULATIVE</span><span class="kv-v">Fused Draft · A/B</span></div>
                <div class="kv-item"><span class="kv-k">TURBO CHIP</span><span class="kv-v" id="rail-turbo-chip">—</span></div>
                <div class="kv-item"><span class="kv-k">ACTIVE CHIP</span><span class="kv-v a" id="rail-clm">—</span></div>
              </div>
            </div>

            <div class="t-card">
              <div class="t-hd"><span>PREFILL &amp; PREFIX CACHE</span><span class="a">NVMe: WARM</span></div>
              <div class="kv-grid">
                <div class="kv-item"><span class="kv-k">PREFILL RATE</span><span class="kv-v b" id="m2-pre-tps">—</span></div>
                <div class="kv-item"><span class="kv-k">TTFT</span><span class="kv-v" id="m2-ttft">—</span></div>
                <div class="kv-item"><span class="kv-k">PROMPT TOK</span><span class="kv-v" id="m2-prompt-tok">0</span></div>
                <div class="kv-item"><span class="kv-k">PREFIX HIT</span><span class="kv-v g" id="m2-prefix-hit">0 (0.0%)</span></div>
              </div>
            </div>

            <div class="t-card">
              <div class="t-hd"><span>TOKEN USE &amp; CONTEXT</span><span id="m2-ctx-pct">0.0%</span></div>
              <div class="kv-grid">
                <div class="kv-item"><span class="kv-k">THINKING</span><span class="kv-v a" id="m2-think-tok">0t</span></div>
                <div class="kv-item"><span class="kv-k">ANSWER</span><span class="kv-v g" id="m2-ans-tok">0t</span></div>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:8px;color:#a7b6b0">
                <span>Context Window</span><span id="m2-ctx-txt">0 / —</span>
              </div>
              <div class="ctx-bar">
                <div class="ctx-fill-pre" id="m2-ctx-bar-pre" style="width:0%"></div>
                <div class="ctx-fill-th" id="m2-ctx-bar-th" style="width:0%"></div>
                <div class="ctx-fill-an" id="m2-ctx-bar-an" style="width:0%"></div>
              </div>
            </div>

            <div class="t-card">
              <div class="t-hd"><span>MEMORY / VRAM LIVE</span><span class="g">100% EXPERTS</span></div>
              <div style="display:flex;justify-content:space-between;font-size:9.5px;font-weight:700">
                <span id="m2-vram-txt">— / — GiB</span><span style="color:#a7b6b0" id="m2-vram-sub">0 MiB MemCards</span>
              </div>
              <div class="vram-stack">
                <div class="v-core" id="m2-v-core" style="width:0%"></div>
                <div class="v-cart" id="m2-v-cart" style="width:0%"></div>
                <div class="v-kv" id="m2-v-kv" style="width:0%"></div>
              </div>
              <div id="m2-vram-breakdown" style="display:flex;justify-content:space-between;font-size:7.5px;color:#93a49e"></div>
            </div>

            <div class="t-card">
              <div class="t-hd"><span>GPU SILICON</span><span id="m2-gpu-src" class="muted">DUTY EST</span></div>
              <div class="gpu-mini-row" style="margin-top:0">
                <span class="gpu-led-bar" id="gpu-led-2"></span>
                <b id="m2-gpu-util">0%</b>
                <span style="margin-left:auto;color:#c9d8d2" id="m2-gpu-clk">— / — MHz</span>
              </div>
              <div class="kv-grid">
                <div class="kv-item"><span class="kv-k">POWER</span><span class="kv-v a" id="m2-gpu-pwr">— W</span></div>
                <div class="kv-item"><span class="kv-k">FAN</span><span class="kv-v" id="m2-gpu-fan">— %</span></div>
                <div class="kv-item"><span class="kv-k">EDGE / HOT</span><span class="kv-v" id="m2-gpu-temp">— / — °C</span></div>
                <div class="kv-item"><span class="kv-k">VRAM TEMP</span><span class="kv-v" id="m2-gpu-vramt">— °C</span></div>
              </div>
            </div>

            <div class="t-card">
              <div class="t-hd"><span>CONTEXT SCALABILITY (p50)</span><span id="m2-scale-summary" class="muted">—</span></div>
              <div class="scale-tbl-wrap">
                <table class="scale-tbl">
                  <thead><tr><th>Ctx</th><th>Reqs</th><th>Hit%</th><th>Dec p50 (p10–90)</th><th>Pre p50 (≥256)</th><th>Pre ms</th></tr></thead>
                  <tbody id="m2-scale-body"><tr><td colspan="6" style="text-align:center;color:#7e8f89">No context buckets yet</td></tr></tbody>
                </table>
              </div>
            </div>

            <div class="t-card" style="flex:1">
              <div class="t-hd"><span>LIVE AUTO-ROUTER TRACE</span><span id="m2-trace-seq">LIVE</span></div>
              <div class="route-log" id="route-log">
                <div style="font-size:8px;color:#7e8f89;padding:6px">No activity yet</div>
              </div>
            </div>
          </aside>
        </div>

        <div class="composer" id="m2-composer">
          <input id="m2-chat-in" type="text" placeholder="Message MEGASLOT-95B via /v1/chat/completions... (Enter)" onkeydown="if(event.key==='Enter')sendChatMessage('m2-chat-in')">
          <button class="send-btn" id="m2-chat-send" onclick="sendChatMessage('m2-chat-in')">SEND ▶</button>
          <button class="send-btn stop" id="m2-chat-stop" style="display:none" onclick="stopChatStream()">■ STOP</button>
        </div>
        <div class="ledger-strip" id="ledger-strip-2"><b class="lk">TODAY'S SAVINGS</b><span>No completed turns yet</span></div>
      </div>
      <div class="status-strip">
        <span class="toast" id="m2-toast">Waiting for a session</span>
      </div>
    </div>
  </section>

  <!-- ================================================================
       TAB 3: LIVING CORE & TRAINING (DUAL-TARGET COMMAND CENTER v4)
       ================================================================ -->
  <section class="view lc-view" id="view-living">
    <!-- Row 1: Top Bezel with Demo State Preview Toggle -->
    <div class="view-banner bevel-out">
      <div class="vb-left">
        <span class="led a"></span>
        <span>LIVING CORE &amp; TRAINING</span>
        <span style="font-size:7.8px;color:#52545c;font-weight:400">100% STANDALONE LOCAL (RX 7900 XTX · 0 €) + OPTIONAL REMOTE GPU (G4 / SSH)</span>
      </div>
      <div class="vb-right">
        <span style="font-size:8px;color:#4a4d54">PREVIEW:</span>
        <div class="preview-switch" role="group" aria-label="Preview Local Offline or Remote GPU state">
          <button id="prev-btn-loc" onclick="setPreviewMode('local')"><span class="led g"></span>LOCAL 100% OFFLINE</button>
          <button id="prev-btn-g4" class="active g4" onclick="setPreviewMode('g4')"><span class="led b"></span>REMOTE GPU: ACTIVE</button>
        </div>
        <span class="chip-dark ok"><span class="led g"></span>GPU-IDLE-GUARD: ON</span>
      </div>
    </div>

    <!-- Row 2: Dual-Hardware Telemetry Bar (collapses Remote in Local Offline mode) -->
    <div class="hw-bar" id="hw-bar">
      <!-- Left Card: LOCAL RIG -->
      <article class="hw-card bevel-out">
        <div class="hw-card-hd">
          <span class="hw-title">
            <svg class="px" width="12" height="10" viewBox="0 0 12 10" aria-hidden="true">
              <rect x="0" y="0" width="12" height="7" fill="#23262d"/><rect x="1" y="1" width="10" height="5" fill="#2b8a56"/>
              <rect x="4" y="7" width="4" height="1" fill="#555"/><rect x="2" y="8" width="8" height="2" fill="#23262d"/>
            </svg>
            <span id="loc-card-title">LOCAL RIG (RX 7900 XTX · 7950X3D · 0 CU)</span>
          </span>
          <div style="display:flex;align-items:center;gap:5px">
            <span class="chip-dark ok" id="sovereign-pill" style="display:none;padding:1px 6px;font-size:7.5px">100% OFFLINE · 0 € · 0 CLOUD</span>
            <span class="engine-badge" id="local-engine-badge"><span class="led g" id="local-engine-led"></span>megaslot-serve: RUNNING</span>
          </div>
        </div>
        <div class="hw-well bevel-in">
          <div class="hw-metrics">
            <div class="hw-m">
              <div class="hw-mk">GPU UTIL</div>
              <div class="hw-mv" id="loc-gpu-val">—</div>
              <div class="hw-bar-seg" id="loc-gpu-seg"></div>
            </div>
            <div class="hw-m">
              <div class="hw-mk">VRAM</div>
              <div class="hw-mv" id="loc-vram-val">— / — GiB</div>
              <div class="hw-bar-seg" id="loc-vram-seg"></div>
            </div>
            <div class="hw-m">
              <div class="hw-mk">THERMAL · POWER</div>
              <div class="hw-mv" id="loc-temp-val">—</div>
              <div class="hw-ms" id="loc-mode-sub">—</div>
            </div>
            <div class="hw-m">
              <div class="hw-mk" id="loc-cpu-lbl">PREFIX RING</div>
              <div class="hw-mv" id="loc-cpu-val">—</div>
              <div class="hw-bar-seg" id="loc-ram-seg"></div>
            </div>
          </div>
        </div>
      </article>

      <!-- Right Card (Expanded): REMOTE GPU (COLAB G4 / SSH LINUX GPU) -->
      <article class="hw-card bevel-out" id="remote-card-full">
        <div class="hw-card-hd">
          <span class="hw-title">
            <svg class="px" width="12" height="10" viewBox="0 0 12 10" aria-hidden="true">
              <rect x="2" y="2" width="8" height="6" fill="#2e5ea8"/><rect x="1" y="4" width="10" height="4" fill="#2e5ea8"/>
              <rect x="4" y="1" width="5" height="3" fill="#5da9ff"/><rect x="2" y="8" width="8" height="1" fill="#183155"/>
            </svg>
            <span id="remote-card-title">COLAB G4 (96 GB BLACKWELL)</span>
            <span class="prov-toggle" role="group" aria-label="Remote provider">
              <button id="prov-g4" class="active" onclick="setRemoteProvider('g4')">G4</button>
              <button id="prov-ssh" onclick="setRemoteProvider('ssh')">SSH</button>
            </span>
          </span>
          <div style="display:flex;align-items:center;gap:4px">
            <button class="sync-led-btn" id="ckpt-sync-btn" onclick="cycleCkptSync()" title="Click to preview synced vs >25m stale warning">
              <span class="led g" id="ckpt-sync-led"></span><span id="ckpt-sync-txt">SYNCED 6m → HF ✓</span>
            </button>
            <button class="g4-state-btn" id="g4-state-btn" onclick="cycleG4State()" title="Click to inspect TRAINING / IDLE WARNING / STOPPED states">
)MS_UI_7";
        s += R"MS_UI_8(              <span class="led g" id="g4-state-led"></span><span id="g4-state-txt">TRAINING</span>
            </button>
          </div>
        </div>
        <div class="hw-well bevel-in">
          <div class="hw-metrics g4-cols">
            <div class="hw-m">
              <div class="hw-mk">GPU · TEMP</div>
              <div class="hw-mv" id="g4-gpu-val">—</div>
              <div class="hw-ms" id="g4-temp-val">—</div>
            </div>
            <div class="hw-m">
              <div class="hw-mk">VRAM (96.0 GiB)</div>
              <div class="hw-mv" id="g4-vram-val">—</div>
              <div class="hw-bar-seg" id="g4-vram-seg"></div>
            </div>
            <div class="hw-m">
              <div class="hw-mk" id="g4-bal-lbl">CU BALANCE · BURN</div>
              <div class="hw-mv a" id="g4-cu-bal">—</div>
              <div class="hw-ms" id="g4-burn-val">—</div>
            </div>
            <div class="hw-m">
              <div class="hw-mk" id="g4-cap-lbl">JOB CU · 20m CKPT SYNC</div>
              <div class="hw-mv" id="g4-job-cu">—</div>
              <div class="hw-bar-seg" id="g4-cap-seg"></div>
            </div>
          </div>
          <button class="kill-btn" id="kill-g4-btn" onclick="stopG4Now()">■ STOP REMOTE NOW</button>
        </div>
      </article>

      <!-- Right Card (Collapsed Pill in Local 100% Offline Mode) -->
      <article class="remote-collapsed bevel-out" id="remote-card-pill" style="display:none">
        <div class="rc-pill">
          <span style="display:inline-flex;align-items:center;gap:5px"><span class="led"></span>REMOTE GPU: OFFLINE</span>
          <span style="font-size:6.8px;color:#8fa19b">OPTIONAL</span>
        </div>
        <button class="snes-btn ghost" style="justify-content:center;padding:3px 6px;font-size:7.5px" onclick="setPreviewMode('g4')">+ CONNECT G4 / SSH HOST</button>
      </article>
    </div>

    <!-- Row 3: Main Split Body (~55% Left | ~45% Right) -->
    <div class="t3-split">
      <!-- LEFT COLUMN (~55%): Execution Target, Job Presets & Live Run Monitor -->
      <article class="t3-left bevel-out">
        <div class="target-bar">
          <div class="target-switch" role="tablist" aria-label="Execution target">
            <button id="tgt-btn-local" onclick="setTarget('local')">
              <svg class="px" width="10" height="9" viewBox="0 0 10 9" aria-hidden="true"><rect x="0" y="0" width="10" height="6" fill="currentColor"/><rect x="1" y="1" width="8" height="4" fill="#14181e"/><rect x="3" y="7" width="4" height="1" fill="currentColor"/><rect x="2" y="8" width="6" height="1" fill="currentColor"/></svg>
              LOCAL (RX 7900 XTX · 100% OFFLINE)
            </button>
            <button id="tgt-btn-g4" class="active g4" onclick="setTarget('g4')">
              <svg class="px" width="11" height="9" viewBox="0 0 11 9" aria-hidden="true"><rect x="2" y="2" width="7" height="5" fill="currentColor"/><rect x="1" y="4" width="9" height="3" fill="currentColor"/><rect x="4" y="1" width="4" height="2" fill="currentColor"/></svg>
              REMOTE GPU (G4 96 GB / SSH)
            </button>
          </div>
          <span style="font-size:7.6px;font-weight:700;color:#41444c" id="tgt-hint"></span>
        </div>

        <!-- Dynamic Presets Well (switches between LOCAL and COLAB G4) -->
        <div class="presets-well bevel-in" id="presets-container"></div>

        <!-- Active Run Live Monitor (Dark CRT Screen) -->
        <div class="run-crt">
          <div class="run-crt-hd">
            <div style="display:flex;align-items:center;gap:6px;min-width:0">
              <span class="pill-sm b-p" id="run-backend-badge">COLAB G4</span>
              <span style="font-weight:700;color:#eef5f1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" id="run-job-title">Slot 1 Δ_t Pure Thinking v5 — SDFT + 40% Anchor-Replay</span>
            </div>
            <span class="pill-sm g-p" id="run-stage-badge">STAGE: TRAIN · LIVE</span>
          </div>

          <div class="run-crt-body">
            <div class="run-metrics-row">
              <span class="rm-item"><span class="rm-k">STEP</span><span class="rm-v b" id="rm-step">—</span></span>
              <span class="rm-item"><span class="rm-k">ETA</span><span class="rm-v a" id="rm-eta">—</span></span>
              <span class="rm-item"><span class="rm-k">THROUGHPUT</span><span class="rm-v g" id="rm-tps">—</span></span>
              <span class="rm-item"><span class="rm-k">LR</span><span class="rm-v" id="rm-lr">—</span></span>
              <span class="rm-item"><span class="rm-k">LOSS</span><span class="rm-v g" id="rm-loss">—</span></span>
              <span class="rm-item"><span class="rm-k">KL</span><span class="rm-v a" id="rm-kl">—</span></span>
            </div>

            <!-- Dual-Sparkline SVG Chart (Loss emerald + KL Anchor amber) -->
            <div class="chart-box">
              <div class="chart-hd">
                <span style="color:#c8d8d2">LOSS &amp; KL ANCHOR TRACE (DUAL-SPARKLINE)</span>
                <div class="chart-legend">
                  <span style="color:#5bf578" id="spark-leg-loss"><span class="lg-dot" style="background:#39d353"></span>Loss</span>
                  <span style="color:#f2c14e" id="spark-leg-kl"><span class="lg-dot" style="background:#f2b43b"></span>KL Anchor</span>
                </div>
              </div>
              <svg id="dual-spark-svg" class="spark-svg" viewBox="0 0 700 185" preserveAspectRatio="xMidYMid meet" aria-label="Training Loss and KL Anchor chart"></svg>
            </div>

            <!-- Opus-#13 Live Health Badges Strip (Demo Preview only) -->
            <div class="opus-strip" id="opus-health-strip" style="display:none">
              <div class="opus-badge">
                <span class="ob-k">KL REMOVED</span>
                <span class="ob-v">18.4% (0.011) <span class="ok-sq">✓</span></span>
              </div>
              <div class="opus-badge">
                <span class="ob-k">GAIN &gt;0.15</span>
                <span class="ob-v">0.12% (&lt;0.5%) <span class="ok-sq">✓</span></span>
              </div>
              <div class="opus-badge">
                <span class="ob-k">CTRL KL [2,9,34,35]</span>
                <span class="ob-v">0.004 nats <span class="ok-sq">✓</span></span>
              </div>
              <div class="opus-badge">
                <span class="ob-k">DE WRONG-LANG</span>
                <span class="ob-v">0.0% <span class="ok-sq">✓</span></span>
              </div>
              <div class="opus-badge">
                <span class="ob-k">LOW-TOK EXP &lt;2K</span>
                <span class="ob-v">0 exp <span class="ok-sq">✓</span></span>
              </div>
            </div>

            <!-- Compact Live Tail Log (last_log_lines[]) -->
            <div class="tail-box">
              <div class="tail-hd">
                <span>LIVE TAIL LOG · last_log_lines[]</span>
                <button class="tail-expand-btn" id="tail-toggle-btn" onclick="toggleTailLog()">+ EXPAND LOG</button>
              </div>
              <div class="tail-lines" id="tail-log-lines"></div>
            </div>
          </div>
        </div>
      </article>

      <!-- RIGHT COLUMN (~45%): Living Core State, Canary-64 & MemCard/Hybrid-SSM -->
      <div class="t3-right">
        <!-- Card 1: Passive Capture & Staging (0 W Extra-GPU) -->
        <article class="wb-panel bevel-out">
          <div class="wb-hd">
            <span>PASSIVE CAPTURE &amp; STAGING</span>
            <span class="badge g-b"><span class="led g"></span>0 W EXTRA-GPU</span>
          </div>
          <div class="wb-well bevel-in" style="padding:5px 7px;gap:3px">
            <div class="stat-row-4">
              <div class="stat-box">
                <span class="sb-k">SESSIONS</span>
                <span class="sb-v" id="lc-sessions">—</span>
                <span class="sb-s">pi · IDE · CLI</span>
              </div>
              <div class="stat-box">
                <span class="sb-k">GOLD EPISODES</span>
                <span class="sb-v g" id="lc-gold">—</span>
                <span class="sb-s">CPU-verified</span>
              </div>
              <div class="stat-box">
                <span class="sb-k">MISTAKE→FIX</span>
                <span class="sb-v a" id="lc-fixes">—</span>
                <span class="sb-s">Diff pairs</span>
              </div>
              <div class="stat-box">
                <span class="sb-k">ANTI-LEAK · PARQUET</span>
                <span class="sb-v r" id="lc-parquet">—</span>
                <span class="sb-s">PII filtered · ready</span>
              </div>
            </div>

            <div class="bucket-grid" id="lc-bucket-grid" style="display:none">
              <div class="bk-row">
                <div class="bk-top"><span class="b"><b>Δ<sub>t</sub></b> Pure Think</span><span><b>418</b> ep</span></div>
                <div class="bk-bar"><div class="bk-fill" style="width:94%;background:#2e5ea8"></div></div>
              </div>
              <div class="bk-row">
                <div class="bk-top"><span class="a"><b>Agentic</b> SW</span><span><b>294</b> ep</span></div>
                <div class="bk-bar"><div class="bk-fill" style="width:66%;background:#d99a26"></div></div>
              </div>
              <div class="bk-row">
                <div class="bk-top"><span style="color:#ff9b9b"><b>UI</b> Craft</span><span><b>112</b> ep</span></div>
                <div class="bk-bar"><div class="bk-fill" style="width:25%;background:#c63737"></div></div>
              </div>
              <div class="bk-row">
                <div class="bk-top"><span class="g"><b>3D</b> CadQuery</span><span><b>64</b> ep</span></div>
                <div class="bk-bar"><div class="bk-fill" style="width:14%;background:#2b8a56"></div></div>
              </div>
            </div>

            <div id="lc-triage-row" style="display:none;justify-content:space-between;font-size:7.1px;color:#9eb0a9;line-height:1.1">
              <span><b>3-Lane Triage:</b> <span class="g">A:612</span> · <span class="a">B:214</span> · <span class="muted">C:62</span></span>
              <span>Last: <b class="b">pi #42</b> (+1) · Harvest: <b class="g" id="harvest-status-sm">IDLE</b></span>
            </div>
          </div>
        </article>

        <!-- Card 2: Core_0 + Slot 0/1/2 + Core v6→v7 Consolidation -->
        <article class="wb-panel bevel-out">
          <div class="wb-hd">
            <span>Core<sub>0</sub> + SLOT 0/1/2 · 128M HOT-POOL</span>
            <span class="badge b-b">MAX 1 LOOPER</span>
          </div>
          <div class="wb-well bevel-in" style="padding:4px 7px;gap:3px">
            <div class="arch-table">
              <div class="arch-row hi">
                <div class="arch-lbl">Core<sub>0</sub> (FROZEN)</div>
                <div>
                  <div class="arch-val">Core v6 REAP @ 2.5 bpw · 6b lm_head</div>
                  <div class="arch-sub">SHA-256 locked · 0 baked decensor · 992..995 masked</div>
                </div>
                <span class="pill-sm b-p">FROZEN</span>
              </div>
              <div class="arch-row cy">
                <div class="arch-lbl">SLOT 0 · OPSDC [S]</div>
                <div>
                  <div class="arch-val">Concise low Thinking (12.4 MiB BF16)</div>
                  <div class="arch-sub">Always-On · reversible α<sub>0</sub> ∈ [0.00, 1.15]</div>
                </div>
                <span class="pill-sm b-p" id="lc-slot0-pill">α₀ 1.00</span>
              </div>
              <div class="arch-row gr">
                <div class="arch-lbl">SLOT 1 · LIVE [S]</div>
                <div>
                  <div class="arch-val">Δ<sub>t</sub> Pure Thinking (15–22 MiB BF16)</div>
                  <div class="arch-sub">Fresh from Core<sub>0</sub> + 40% Anchor-Replay (zero drift)</div>
                </div>
                <span class="pill-sm g-p">ACTIVE</span>
              </div>
              <div class="arch-row am">
                <div class="arch-lbl">SLOT 2 · DEMAND</div>
                <div>
                  <div class="arch-val">SW [S/S+] | UI [S] | 3D [S+ 9.2M→M 26.9M]</div>
                  <div class="arch-sub">128 MiB VRAM Hot-Pool (0 µs swap) · TRELLIS.2 ext. HIP</div>
                </div>
                <span class="pill-sm a-p">0µs SWAP</span>
              </div>
            </div>

            <div class="prog-box">
              <div class="prog-hd">
                <span>QUARTERLY Core v6 → Core v7</span>
                <span class="a" id="lc-consol-txt">— / 50,000</span>
              </div>
              <div class="prog-track" id="consolidation-bar"></div>
            </div>

            <div class="action-bar">
              <button class="snes-btn primary-b" style="padding:3px 9px;font-size:8px" onclick="openBundleModal()">↑ Δ_t-BUNDLE / LOCAL OR REMOTE</button>
              <span style="font-size:7.4px;color:#a5b6b0">Local: <b class="g">0 €</b> (~2–4h) · G4: <b class="a">~18 CU</b> (~20m)</span>
            </div>
          </div>
        </article>

        <!-- Card 3: Canary-64 Rollback Gate & 1.5 MiB MTP-Head-Heal -->
        <article class="wb-panel bevel-out">
          <div class="wb-hd">
            <span>CANARY-64 GATE &amp; 1.5 MiB MTP-HEAD-HEAL</span>
            <div style="display:flex;align-items:center;gap:4px">
              <span class="badge g-b" id="lc-bpb-badge">BPB: —</span>
              <span class="badge g-b">canary_report.json</span>
            </div>
          </div>
          <div class="wb-well bevel-in" style="padding:5px 7px;gap:3px">
            <div class="canary-top">
              <div class="gate-badge">
)MS_UI_8";
        s += R"MS_UI_9(                <div class="gate-big" id="lc-canary-big">—</div>
                <div class="gate-lbl" id="lc-canary-lbl">PENDING</div>
                <div class="gate-sub" id="lc-canary-term">Term: —</div>
                <div class="gate-sub" style="color:#79b8ff" id="lc-canary-kl">KL: —</div>
              </div>
              <div class="domain-bars" id="canary-bars"></div>
            </div>

            <div class="mtp-heal-box">
              <div style="min-width:0">
                <div style="font-size:7px;color:#8fa19b;font-weight:700">1.5 MiB MTP-HEAD-HEAL</div>
                <div style="font-size:8.5px;font-weight:700;margin-top:1px;white-space:nowrap" id="mtp-heal-line">
                  MTP Δp = <span class="a">-0.4 pp</span> → <span class="g">SKIPPED (&lt;1 pp)</span>
                </div>
              </div>
              <button class="snes-btn ghost" style="padding:2px 6px;font-size:7px" onclick="toggleMtpHeal()" id="mtp-preview-btn">HEAL PREVIEW</button>
            </div>

            <div class="action-bar">
              <button class="snes-btn danger" style="padding:3px 8px;font-size:8px" onclick="rollbackDelta()">↩ ROLLBACK Δ_{t-1}</button>
              <span style="font-size:7.5px;color:#9ab0a9">Slot 1 Δ_t v4 → v3 · Atomic manifest</span>
            </div>
          </div>
        </article>

        <!-- Card 4: Compact MemCard V2.5 (0 MiB CPU) & Raw .msess -->
        <article class="wb-panel bevel-out">
          <div class="wb-hd">
            <span>MemCard V2.5 (0 MiB CPU) &amp; .msess</span>
            <span class="badge a-b">POST-WRITE BAN WARN</span>
          </div>
          <div class="wb-well bevel-in" style="padding:4px 7px;gap:3px">
            <div style="font-size:6.8px;color:#9eb0a9;display:flex;justify-content:space-between">
              <span>10–30ms CPU: <b>BM25F + Lockfile + blink-code-16M + bekko-a25m</b></span>
              <span class="g">0 MiB VRAM</span>
            </div>
            <div class="mem-cards-3" id="lc-mem-cards">
              <div style="grid-column:1/-1;font-size:7.5px;color:#8fa19b;padding:4px;text-align:center">No memory cards</div>
            </div>

            <div class="prog-box" style="gap:2px">
              <div style="display:flex;justify-content:space-between;font-size:7.3px;color:#dce7e2">
                <span>Prefix Slots: <b class="b" id="lc-prefix-slots">—</b></span>
                <span class="pill-sm g-p" style="font-size:6.6px;padding:0 4px" id="lc-statetier-pill">STATETIER_INT8=—</span>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:7.3px;color:#a5b6b0">
                <span>Ctx <b class="g" id="lc-ctx-live">—</b></span>
                <span id="lc-mslot-boot"></span>
              </div>
              <div class="prog-track" style="height:6px;grid-template-columns:repeat(22,1fr)" id="clean-slate-bar"></div>
            </div>
          </div>
        </article>
      </div>
    </div>

    <!-- Row 4: Status Strip -->
    <div class="status-strip" style="padding-top:0">
      <span class="toast" id="lc-toast">Connecting…</span>
    </div>
  </section>

  <!-- ================================================================
       TAB 4: SETTINGS (2×2 HARDWARE CONTROL PANEL)
       ================================================================ -->
  <section class="view set-view" id="view-settings">
    <div class="view-banner bevel-out">
      <div class="vb-left">
        <span class="led r"></span>
        <span>MEGASLOT RUNTIME SETTINGS</span>
      </div>
      <div class="vb-right">
        <span class="chip-dark ok"><span class="led g"></span>/health 200 OK</span>
        <span class="chip-dark" id="set-profile-chip">BACKEND: —</span>
        <button class="snes-btn primary-b" style="padding:3px 10px;font-size:8.5px" onclick="saveSettings()">APPLY CONFIG</button>
      </div>
    </div>

    <div class="set-grid">
      <!-- 1: Reasoning & Sampling Defaults -->
      <article class="wb-panel bevel-out">
        <div class="wb-hd">
          <span>1 · REASONING &amp; SAMPLING DEFAULTS</span>
          <span class="badge a-b">THINKING + TERMINATION</span>
        </div>
        <div class="wb-well bevel-in">
          <div class="cfg-row">
            <div class="cfg-lbl">Default Effort<small>Live server default (/api/config)</small></div>
            <div class="cfg-ctrl">
              <div class="seg-select amber" id="effort-sel">
                <button data-effort="none" onclick="setLiveEffort('none')">NONE</button>
                <button data-effort="low" onclick="setLiveEffort('low')">LOW</button>
                <button data-effort="high" class="active" onclick="setLiveEffort('high')">HIGH</button>
                <button data-effort="max" onclick="setLiveEffort('max')">MAX</button>
                <button data-effort="persistent" onclick="setLiveEffort('persistent')">PERSIST</button>
              </div>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Effort Switch Mode<small>Live cache behavior on mid-chat changes</small></div>
            <div class="cfg-ctrl">
              <div class="seg-select" id="effort-mode-sel">
                <button data-emode="exact" class="active" onclick="setEffortSwitchMode('exact')">EXACT</button>
                <button data-emode="append" onclick="setEffortSwitchMode('append')">APPEND</button>
                <button data-emode="cap" onclick="setEffortSwitchMode('cap')">CAP</button>
              </div>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">--think-budget (Not-Limit)<small>OFF = unlimited (Effort controls thinking)</small></div>
            <div class="cfg-ctrl">
              <div class="seg-select" id="budget-sel">
                <button class="active" onclick="setBudget('OFF',this)">OFF</button>
                <button onclick="setBudget('768',this)">768</button>
                <button onclick="setBudget('2048',this)">2048</button>
                <button onclick="setBudget('4096',this)">4096</button>
              </div>
              <span class="ro-chip">Active: <b id="budget-val">OFF (Unlim.)</b></span>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Sampling Preset<small>T=0.0 code vs. bilingual DE/EN chat</small></div>
            <div class="cfg-ctrl">
              <div class="seg-select green" id="preset-sel">
                <button class="active" onclick="setSampling('code',this)">Deterministic Code (T=0.0)</button>
                <button onclick="setSampling('chat',this)">Bilingual DE/EN (T=1.0, min_p=0.005)</button>
              </div>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Effective Values<small>Live decoder parameters</small></div>
            <div class="cfg-ctrl">
              <span class="ro-chip">temp: <b id="s-temp">0.00</b></span>
              <span class="ro-chip">top_p: <b id="s-topp">1.00</b></span>
              <span class="ro-chip">min_p: <b id="s-minp">0.000</b></span>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Termination State Machine<small>Read-only server guardrails (boot config)</small></div>
            <div class="cfg-ctrl">
              <span class="ro-chip">B_soft: <b>8192</b></span>
              <span class="ro-chip">B_hard: <b>16384</b></span>
              <span class="ro-chip">MODE: <b class="g">BOOT</b></span>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">UI Scale (1080p / 1440p)<small>Proportional zoom · saved in localStorage</small></div>
            <div class="cfg-ctrl">
              <div class="seg-select" id="scale-sel">
                <button data-scale="auto" onclick="setUiScale('auto')">AUTO</button>
                <button data-scale="1" onclick="setUiScale('1')">100%</button>
                <button data-scale="1.15" onclick="setUiScale('1.15')">115%</button>
                <button data-scale="1.25" onclick="setUiScale('1.25')">125%</button>
                <button data-scale="1.35" onclick="setUiScale('1.35')">135%</button>
                <button data-scale="1.5" onclick="setUiScale('1.5')">150%</button>
              </div>
              <span class="ro-chip">eff: <b id="scale-eff-val">100%</b></span>
            </div>
          </div>
        </div>
      </article>

      <!-- 2: TurboChip & Speculative Engine -->
      <article class="wb-panel bevel-out">
        <div class="wb-hd">
          <span>2 · TURBOCHIP v3 &amp; SPECULATIVE ENGINE</span>
          <span class="badge g-b" id="set-turbo-badge">—</span>
        </div>
        <div class="wb-well bevel-in">
          <div class="cfg-row">
            <div class="cfg-lbl">Turbo Mode<small>Live drafter tier (POST /api/config)</small></div>
            <div class="cfg-ctrl">
              <div class="seg-select green" id="cfg-turbo-sel">
                <button data-turbo="0" onclick="setLiveTurbo(0)">T0 M=1</button>
                <button data-turbo="1" onclick="setLiveTurbo(1)">T1 FastMTP</button>
                <button data-turbo="2" class="active" onclick="setLiveTurbo(2)">T2 +clm</button>
              </div>
              <span class="ro-chip">active: <b class="g" id="set-turbo-ro">—</b></span>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">MTP_CHAIN_K<small>Read-only boot telemetry from /api/stats</small></div>
            <div class="cfg-ctrl">
              <span class="ro-chip">mtp_draft_k: <b id="set-mtp-k">—</b></span>
              <span class="ro-chip">verify_k_max: <b id="set-verify-k">—</b></span>
              <span class="ro-chip">verify_cap: <b id="set-verify-cap">—</b></span>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">EVICT &amp; .clm Live<small>Runtime switches (POST /api/config)</small></div>
            <div class="cfg-ctrl" style="gap:6px">
              <button class="toggle-sw" id="cfg-evict-btn" onclick="toggleLiveCfgBool('evict')">
                <span class="tsw-track on" id="cfg-evict-track"><span class="tsw-knob"></span></span>
                <span>EVICT</span>
              </button>
              <button class="toggle-sw" id="cfg-clm-spec-btn" onclick="toggleLiveCfgBool('clm_spec')">
                <span class="tsw-track on" id="cfg-clm-spec-track"><span class="tsw-knob"></span></span>
                <span>clm_spec</span>
              </button>
              <button class="toggle-sw" id="cfg-clm-autosave-btn" onclick="toggleLiveCfgBool('clm_autosave')">
                <span class="tsw-track on" id="cfg-clm-autosave-track"><span class="tsw-knob"></span></span>
                <span>autosave</span>
              </button>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">.clm Hot Path<small>Active DDR5/RAM cache directory</small></div>
            <div class="cfg-ctrl">
              <input class="retro-input" id="set-clm-hot" style="width:290px" readonly value="(not set)">
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">.clm Cold Path &amp; Status<small>NVMe archive (read-only from /v1/clm/stats)</small></div>
            <div class="cfg-ctrl">
              <input class="retro-input" id="set-clm-cold" style="width:205px" readonly value="(not set)">
              <span class="ro-chip">sidecar: <b id="set-clm-ro">—</b></span>
            </div>
          </div>
        </div>
      </article>

      <!-- 3: Context, Prefix Cache & Runtime Steering -->
      <article class="wb-panel bevel-out">
        <div class="wb-hd">
          <span>3 · CONTEXT, .msess CACHE &amp; STEERING</span>
          <span class="badge b-b">.msess RAW · .mslot</span>
        </div>
        <div class="wb-well bevel-in">
          <div class="cfg-row">
            <div class="cfg-lbl">Context Cap &amp; KV<small>Read-only boot configuration (/api/stats)</small></div>
            <div class="cfg-ctrl">
              <span class="ro-chip">cap: <b id="set-ctx-cap">—</b></span>
              <span class="ro-chip">kv_cache: <b class="b" id="set-kv-ro">—</b></span>
              <span class="ro-chip">statetier_int8: <b id="set-st-i8">—</b></span>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Slot 0 · OPSDC [S]<small>12.4 MiB BF16 · Concise low (reversible α₀)</small></div>
            <div class="cfg-ctrl" style="gap:8px">
              <button class="toggle-sw" id="set-opsdc-toggle" onclick="toggleOpsdcSlot0()">
                <span class="tsw-track on" id="set-opsdc-track"><span class="tsw-knob"></span></span>
                <span id="set-opsdc-state">ON</span>
              </button>
)MS_UI_9";
        s += R"MS_UI_10(              <label style="font-size:8px;display:flex;align-items:center;gap:4px">
                α<sub>0</sub> <input type="range" id="set-opsdc-slider" class="retro-slider" style="width:96px" min="0" max="115" step="5" value="100" oninput="setOpsdcAlpha(this.value/100)">
                <b class="b" id="set-opsdc-val">1.00</b>
              </label>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Pinned Slot-2 Adapter<small>Under turn gate (HTTP 409 if busy)</small></div>
            <div class="cfg-ctrl">
              <select class="cfg-live-sel" id="cfg-pinned-lora" onchange="setPinnedLoraLive(this.value)">
                <option value="">(none / auto)</option>
              </select>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">SSD Cache Limit<small id="cfg-spill-path">Path: (boot flag)</small></div>
            <div class="cfg-ctrl" style="flex-direction:column;align-items:flex-end;gap:2px">
              <div style="display:flex;align-items:center;gap:5px">
                <input class="retro-input" id="cfg-spill-limit" type="number" min="1" max="16384" style="width:62px" value="100" oninput="previewSpillLimitLive()">
                <span style="font-size:8px;color:#b7c6c0">GiB</span>
                <button class="snes-btn primary-b" id="cfg-spill-apply" style="padding:2px 7px;font-size:7.5px" onclick="applySpillLimitLive()">APPLY</button>
              </div>
              <div class="spill-preview-txt" id="cfg-spill-preview">SSD spill disabled or awaiting /api/config</div>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">--living-core-dir<small>One-way read-only lock (false → true only)</small></div>
            <div class="cfg-ctrl">
              <input class="retro-input" id="set-lc-dir" style="width:170px" readonly value="data/living_core">
              <span class="ro-chip" id="set-lc-mode"><b>R/W</b></span>
              <button class="snes-btn lock-btn" id="cfg-lc-ro-btn" onclick="lockLivingCoreReadonly()">LOCK RO</button>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">--decensor (Opt-in)<small id="set-dec-map">Not loaded (pass --decensor &lt;map&gt;)</small></div>
            <div class="cfg-ctrl" style="gap:8px">
              <button class="toggle-sw" id="set-dec-toggle" onclick="toggleDecensorMain()">
                <span class="tsw-track" id="set-dec-track"><span class="tsw-knob"></span></span>
                <span id="set-dec-state">OFF</span>
              </button>
              <label style="font-size:8px;display:flex;align-items:center;gap:4px">
                Think <input type="range" id="set-dec-th-slider" class="retro-slider" style="width:72px" min="0" max="200" step="5" value="100" oninput="document.getElementById('dc-th').textContent=(this.value/100).toFixed(2)" onchange="updateDecensorSliders()">
                <b class="a" id="dc-th">1.00</b>
              </label>
              <label style="font-size:8px;display:flex;align-items:center;gap:4px">
                Ans <input type="range" id="set-dec-an-slider" class="retro-slider" style="width:72px" min="0" max="200" step="5" value="120" oninput="document.getElementById('dc-an').textContent=(this.value/100).toFixed(2)" onchange="updateDecensorSliders()">
                <b class="a" id="dc-an">1.20</b>
              </label>
            </div>
          </div>
          <div class="cfg-row">
            <div class="cfg-lbl">Core &amp; Pool Guards<small>128 MiB VRAM hot-pool · IDs 992..995 masked</small></div>
            <div class="cfg-ctrl">
              <span class="ro-chip" id="set-kvhost-chip" style="display:none">KV_HOST: <b class="g">DDR5 64 GiB</b></span>
              <span class="ro-chip" id="set-idxint4-chip" style="display:none">IDX_INT4: <b class="g">ACTIVE</b></span>
              <span class="ro-chip">POOL: <b class="b">128M·0µs</b></span>
            </div>
          </div>
        </div>
      </article>

      <!-- 4: API Clients & Server Health -->
      <article class="wb-panel bevel-out">
        <div class="wb-hd">
          <span>4 · API CLIENTS (pi / CLAUDE CODE / OPENAI)</span>
          <span class="badge g-b" id="set-origin-badge">LOCAL</span>
        </div>
        <div class="wb-well bevel-in" style="gap:6px">
          <div style="display:grid;grid-template-columns:1fr auto auto;gap:7px;align-items:center">
            <div style="display:flex;align-items:center;gap:6px">
              <span style="font-size:8.5px;font-weight:700;color:#9cb0a8">ENDPOINT</span>
              <input class="retro-input" id="set-endpoint-in" style="flex:1" readonly value="">
            </div>
            <input class="retro-input" id="set-api-key" type="password" style="width:128px" placeholder="API key (opt)" title="Optional Bearer token stored in localStorage">
            <span class="ro-chip" title="Same-origin / loopback CORS enforced by server">CORS: <b class="g">SAME-ORIGIN</b></span>
          </div>

          <div style="flex:1;display:flex;flex-direction:column;min-height:0">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <div class="snippet-tabs">
                <button class="sn-tab active" onclick="showSnippet('pi',this)">pi</button>
                <button class="sn-tab" onclick="showSnippet('claude',this)">~/.claude/settings.json</button>
                <button class="sn-tab" onclick="showSnippet('curl',this)">curl</button>
              </div>
              <button class="snes-btn ghost" style="padding:3px 9px;font-size:8px" onclick="copySnippet()">COPY SNIPPET</button>
            </div>
            <pre class="snippet" id="api-snippet"></pre>
          </div>

          <div class="health-row">
            <span class="chip-dark" id="set-health-chip"><span class="led" id="set-health-led"></span>/health —</span>
            <span class="chip-dark" id="set-stats-chip"><span class="led" id="set-stats-led"></span>/api/stats —</span>
            <span class="chip-dark" id="set-lc-chip"><span class="led" id="set-lc-led"></span>/v1/living-core —</span>
            <span class="chip-dark" id="set-uptime-chip">Uptime: —</span>
          </div>
        </div>
      </article>
    </div>

    <div class="status-strip">
      <span class="toast" id="set-toast"></span>
    </div>
  </section>
</div>

<!-- COLAB Δ_t-BUNDLE MODAL -->
<div class="modal-backdrop" id="bundle-modal" onclick="if(event.target===this)closeBundleModal()">
  <div class="modal-box bevel-out">
    <div style="display:flex;justify-content:space-between;align-items:center;padding:4px 6px 8px;font-size:10.5px;font-weight:700">
      <span>Δ<sub>t</sub>-BUNDLE · LOCAL OR REMOTE TRIGGER</span>
      <button class="snes-btn" style="padding:2px 8px;font-size:8.5px" onclick="closeBundleModal()">✕ CLOSE</button>
    </div>
    <div class="modal-well bevel-in">
      <div style="font-size:9.5px;line-height:1.45">
        Frozen snapshot ready for cloud Slot-1 <b class="b">Δ<sub>t</sub> Pure Thinking</b> refresh from <code>Core_0 (Core v6)</code> + <code>40% Anchor-Replay</code>:
      </div>
      <div class="ro-chip" id="bundle-meta-chip" style="padding:6px 9px;font-size:9px">No staging bundle ready</div>
      <pre class="snippet" id="colab-cmd">python scripts/living_core_trigger.py --bundle staging_ready.parquet --max-cu-cap 40 --auto-stop</pre>
      <div style="display:flex;justify-content:flex-end;gap:8px">
        <button class="snes-btn primary-g" style="padding:4px 10px;font-size:8.5px" onclick="queueLivingCoreAction('prepare-bundle',{target:'local'});closeBundleModal()">QUEUE LOCAL BUNDLE</button>
        <button class="snes-btn primary-b" style="padding:4px 10px;font-size:8.5px" onclick="queueLivingCoreAction('prepare-bundle',{target:'remote'});closeBundleModal()">QUEUE REMOTE BUNDLE</button>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px">
        <button class="snes-btn primary-b" onclick="copyText(document.getElementById('colab-cmd').textContent,'Colab G4 command copied!')">COPY 1-CLICK COMMAND</button>
        <button class="snes-btn" onclick="closeBundleModal()">DONE</button>
      </div>
    </div>
  </div>
</div>

<script>
const DELTA_SVG = `<svg class="delta-svg" viewBox="0 0 10 10" aria-label="Delta"><polygon points="5,1 9,9 1,9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="miter"/></svg>`;

const ICONS = {
  wave:'<rect x="1" y="5" width="1" height="2" fill="#fff"/><rect x="2" y="3" width="1" height="2" fill="#fff"/><rect x="3" y="2" width="1" height="2" fill="#f2c14e"/><rect x="4" y="4" width="1" height="4" fill="#fff"/><rect x="5" y="6" width="1" height="2" fill="#fff"/><rect x="6" y="3" width="1" height="3" fill="#fff"/><rect x="7" y="2" width="1" height="2" fill="#f2c14e"/><rect x="8" y="4" width="1" height="3" fill="#fff"/>',
  code:'<rect x="2" y="2" width="1" height="2" fill="#fff"/><rect x="1" y="4" width="1" height="2" fill="#f2c14e"/><rect x="2" y="6" width="1" height="2" fill="#fff"/><rect x="4" y="2" width="2" height="6" fill="#fff"/><rect x="7" y="2" width="1" height="2" fill="#fff"/><rect x="8" y="4" width="1" height="2" fill="#f2c14e"/><rect x="7" y="6" width="1" height="2" fill="#fff"/>',
  grid:'<rect x="1" y="1" width="3" height="3" fill="#fff"/><rect x="5" y="1" width="4" height="3" fill="#f2c14e"/><rect x="1" y="5" width="4" height="3" fill="#ffd2d2"/><rect x="6" y="5" width="3" height="3" fill="#fff"/>',
  cube:'<rect x="3" y="1" width="4" height="2" fill="#fff"/><rect x="1" y="3" width="8" height="2" fill="#ffe7a8"/><rect x="1" y="5" width="4" height="4" fill="#fff"/><rect x="5" y="5" width="4" height="4" fill="#704e0c"/>',
  bot: '<rect x="2" y="1" width="6" height="5" fill="#fff"/><rect x="3" y="3" width="1" height="1" fill="#23252a"/><rect x="6" y="3" width="1" height="1" fill="#23252a"/><rect x="1" y="6" width="8" height="3" fill="#dcd2f5"/><rect x="4" y="0" width="2" height="1" fill="#f2c14e"/>',
  loop:'<rect x="2" y="2" width="6" height="1" fill="#fff"/><rect x="1" y="3" width="1" height="4" fill="#fff"/><rect x="8" y="3" width="1" height="4" fill="#f2c14e"/><rect x="2" y="7" width="6" height="1" fill="#fff"/><rect x="6" y="1" width="2" height="1" fill="#f2c14e"/>'
};
const iconSvg = (k, bg, sz=22) => `<svg class="px" width="${sz}" height="${sz}" viewBox="0 0 10 10"><rect width="10" height="10" fill="${bg}"/>${ICONS[k]||ICONS.code}</svg>`;
const goldPins = () => `<div class="pcb-edge">${'<div class="gold-pin"></div>'.repeat(8)}</div>`;
const cartRibs = () => `<div class="cart-ribs">${'<div class="rib"></div>'.repeat(5)}</div>`;
const segHtml = (filled, total, cls) => Array.from({length:total}, (_,i) => `<div class="hs ${i < filled ? cls : ''}"></div>`).join('');

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmtTok(n) {
  n = Number(n || 0);
  if (n >= 1000000) return (n / 1000000).toFixed(2) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
  return String(Math.round(n));
}
function fmtUptime(s) {
  s = Math.max(0, Math.floor(Number(s || 0)));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}h ${m}m` : (m > 0 ? `${m}m ${sec}s` : `${sec}s`);
}

// ---------- Persistent Client Settings ----------
const STORAGE_KEY = 'megaslot_ui_v4_cfg';
let uiCfg = { effort: 'HIGH', thinkBudget: -1, temp: 0.0, topP: 1.0, minP: 0.0, apiKey: '', uiScale: 'auto' };
try {
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || 'null');
  if (saved && typeof saved === 'object') Object.assign(uiCfg, saved);
} catch (_) {}
function saveCfgLocal() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(uiCfg)); } catch (_) {}
}
const SCALE_CYCLE = ['auto', '1', '1.15', '1.25', '1.35', '1.5'];
function computeUiScale(pref, vw, vh) {
  let eff = 1.0;
  if (!pref || pref === 'auto') {
    if (vw <= 1600) eff = 1.0;
    else if (vw <= 2050) eff = 1.15;
    else if (vw <= 2600) eff = 1.35;
    else eff = 1.50;
    const maxByH = Math.max(1.0, vh / 880);
    eff = Math.min(eff, maxByH);
  } else {
    const parsed = parseFloat(pref);
    eff = Number.isFinite(parsed) ? Math.min(2.0, Math.max(0.85, parsed)) : 1.0;
  }
  return Math.round(eff * 100) / 100;
}
function applyUiScale() {
  const pref = String(uiCfg.uiScale || 'auto');
  const eff = computeUiScale(pref, window.innerWidth || 1440, window.innerHeight || 900);
  const app = document.querySelector('.app');
  if (app) {
    app.style.zoom = String(eff);
    app.style.width = (100 / eff) + 'vw';
    app.style.height = (100 / eff) + 'vh';
  }
  const pctLbl = Math.round(eff * 100) + '%';
  const btn = document.getElementById('btn-scale-toggle');
  if (btn) btn.textContent = pref === 'auto' ? ('AUTO ' + pctLbl) : pctLbl;
  const valEl = document.getElementById('scale-eff-val');
  if (valEl) valEl.textContent = pctLbl + (pref === 'auto' ? ' (auto)' : '');
  const sel = document.getElementById('scale-sel');
  if (sel) {
    sel.querySelectorAll('button').forEach(b => {
      b.classList.toggle('active', b.dataset.scale === pref);
    });
  }
}
function setUiScale(pref) {
  uiCfg.uiScale = SCALE_CYCLE.includes(String(pref)) ? String(pref) : 'auto';
  saveCfgLocal();
  applyUiScale();
  const eff = computeUiScale(uiCfg.uiScale, window.innerWidth || 1440, window.innerHeight || 900);
  setToast(`UI Scale set to ${uiCfg.uiScale === 'auto' ? 'AUTO (' + Math.round(eff * 100) + '%)' : Math.round(eff * 100) + '%'}`, 5000);
}
)MS_UI_10";
        s += R"MS_UI_10B(// ---------- Hardware micro-FX ----------
// Snapshots re-render at up to 10 Hz. Skipping identical markup keeps nodes (and their animations) alive.
const htmlCache = new WeakMap();
function setHtml(el, html) {
  if (!el || htmlCache.get(el) === html) return;
  htmlCache.set(el, html);
  el.innerHTML = html;
}

// One-shot effects live in data-fx (not a class) because renderers rewrite className on every snapshot.
// Each effect's longest keyframe is named "fx-<name>"; its animationend clears the attribute.
const FX_STORE_KEY = 'megaslot_pixel_fx';
const fxReduced = window.matchMedia('(prefers-reduced-motion: reduce)');
let fxMasterOn = true;
try { if (localStorage.getItem(FX_STORE_KEY) === '0') fxMasterOn = false; } catch (_) {}
function applyPixelFxPref() {
  if (!document.body) return;
  document.body.classList.toggle('no-pixel-fx', !fxMasterOn);
  document.body.classList.toggle('pixel-fx-force', !!fxMasterOn);
  const tr = document.getElementById('cfg-pixelfx-track');
  const st = document.getElementById('cfg-pixelfx-state');
  if (tr) tr.className = 'tsw-track' + (fxMasterOn ? ' on' : '');
  if (st) st.textContent = fxMasterOn ? 'ON' : 'OFF';
}
function togglePixelFx() {
  fxMasterOn = !fxMasterOn;
  try { localStorage.setItem(FX_STORE_KEY, fxMasterOn ? '1' : '0'); } catch (_) {}
  applyPixelFxPref();
  const tr = document.getElementById('cfg-pixelfx-track');
  if (tr) playFx(tr, fxMasterOn ? 'sw-on' : 'sw-off');
  if (typeof setToast === 'function') setToast('Pixel FX animations: ' + (fxMasterOn ? 'ON' : 'OFF'), 3500);
  fxSaved('set-toast', 'view-settings');
}

const fxStops = new WeakMap();
function playFx(node, name) {
  if (!node) return;
  const stopPrev = fxStops.get(node);
  if (stopPrev) {
    stopPrev();
    void node.getBoundingClientRect(); // flush styles so a re-triggered animation restarts
  }
  if (!fxMasterOn) return;
  const stop = () => {
    clearTimeout(timer);
    node.removeEventListener('animationend', onEnd);
    fxStops.delete(node);
    delete node.dataset.fx;
  };
  const onEnd = ev => { if (ev.animationName === 'fx-' + name) stop(); };
  const timer = setTimeout(stop, 820); // hidden tabs and replaced nodes never fire animationend
  fxStops.set(node, stop);
  node.addEventListener('animationend', onEnd);
  node.dataset.fx = name;
}

const FX_FAN_SVG = '<svg class="px fx-gpu-fan" viewBox="0 0 13 13" aria-hidden="true"><rect x="1" y="1" width="11" height="11" fill="#0d1218" stroke="#2a3848" stroke-width="1"/><g class="fan-b"><rect x="5" y="2" width="3" height="4" fill="currentColor"/><rect x="5" y="7" width="3" height="4" fill="currentColor"/><rect x="2" y="5" width="4" height="3" fill="currentColor"/><rect x="7" y="5" width="4" height="3" fill="currentColor"/></g><rect x="5" y="5" width="3" height="3" fill="#0d1218"/><rect x="6" y="6" width="1" height="1" fill="#ffd97d"/></svg>';
const FX_EKG_SVG = '<span class="fx-ekg-wrap" id="fx-core-ekg" aria-hidden="true"><svg class="px fx-ekg-trace" viewBox="0 0 64 11"><path d="M0 6h7l2-4 2 7 2-5 2 2h17l2-4 2 7 2-5 2 2h18" fill="none" stroke="currentColor" stroke-width="1.3"/></svg></span>';
const FX_CHONK_SVG = '<svg class="px fx-chonk" id="fx-top-chonk" data-mood="idle" viewBox="0 0 12 12" aria-hidden="true"><g class="ch-body"><rect x="1" y="2" width="10" height="8" fill="#182028"/><rect x="2" y="1" width="8" height="1" fill="#2e5ea8"/><rect x="2" y="3" width="8" height="5" fill="#0c1218"/><rect class="ch-eo" x="3" y="4" width="2" height="2" fill="#39d353"/><rect class="ch-eo" x="7" y="4" width="2" height="2" fill="#39d353"/><rect class="ch-eb" x="3" y="5" width="2" height="1" fill="#39d353"/><rect class="ch-eb" x="7" y="5" width="2" height="1" fill="#39d353"/><rect class="ch-eh" x="3" y="4" width="2" height="1" fill="#6ee7b7"/><rect class="ch-eh" x="7" y="4" width="2" height="1" fill="#6ee7b7"/><rect class="ch-eh" x="5" y="6" width="2" height="1" fill="#6ee7b7"/><rect x="3" y="10" width="2" height="1" fill="#e0b341"/><rect x="7" y="10" width="2" height="1" fill="#e0b341"/></g><rect class="ch-fx" x="9" y="0" width="2" height="2" fill="#ffd97d"/></svg>';
const FX_QUIPS = [
  '1UP! Core v6 warm in VRAM — 0 cold reloads!',
  'FastMTP-v6-256 v3 turbo jets armed!',
  'Blowing on Cartridge Slot 2... contact pins gleaming!',
  'RX 7900 XTX 24 GiB · 100% sovereign local silicon!',
  'Prefix Cache Hit Streak: +9001 XP!',
  'MegaSlot-95B · Zero cloud, pure stepped pixel craft!'
];
let fxQuipIdx = 0;
let fxWidgetsReady = false;
const fxTailPaused = new Map();

function fxBindTailWheel(root) {
  if (!root || root.dataset.fxWheelBound === '1') return;
  root.dataset.fxWheelBound = '1';
  root.addEventListener('scroll', ev => {
    const t = ev.target;
    if (!t || !t.classList || !t.classList.contains('blk-tail') || !t.dataset.bkey) return;
    const atBot = (t.scrollHeight - t.scrollTop - t.clientHeight) <= 8;
    if (atBot) fxTailPaused.delete(t.dataset.bkey);
    else fxTailPaused.set(t.dataset.bkey, t.scrollTop);
  }, true);
  root.addEventListener('wheel', ev => {
    const t = ev.target.closest && ev.target.closest('.blk-tail[data-bkey]');
    if (!t || t.classList.contains('blk-expanded') || t.scrollHeight <= t.clientHeight + 1) return;
    const atBot = (t.scrollHeight - t.scrollTop - t.clientHeight) <= 8;
    if (ev.deltaY < 0) {
      fxTailPaused.set(t.dataset.bkey, Math.max(0, t.scrollTop + ev.deltaY));
      if (t.scrollTop > 0) ev.stopPropagation();
    } else if (ev.deltaY > 0) {
      if (!atBot) ev.stopPropagation();
      else fxTailPaused.delete(t.dataset.bkey);
    }
  }, { passive: true });
}

function fxBuildWidgets() {
  if (fxWidgetsReady) return;
  fxWidgetsReady = true;
  applyPixelFxPref();
  const brand = document.querySelector('.brand-group');
  if (brand && !brand.querySelector('.fx-egg-coin')) {
    const coin = document.createElement('span');
    coin.className = 'fx-egg-coin';
    coin.setAttribute('aria-hidden', 'true');
    coin.textContent = '+1UP ★';
    brand.prepend(coin);
    brand.title = 'MEGASLOT-95B (click for retro quirk)';
    brand.addEventListener('click', () => {
      playFx(brand, 'egg');
      const q = FX_QUIPS[fxQuipIdx++ % FX_QUIPS.length];
      if (typeof toast === 'function') toast(q, 3500);
      if (typeof setToast === 'function') setToast(q, 3500);
    });
  }
  const corePill = document.getElementById('top-core-pill');
  if (corePill && !document.getElementById('fx-core-ekg')) corePill.insertAdjacentHTML('beforeend', FX_EKG_SVG);
  const genPill = document.getElementById('top-gen-pill');
  if (genPill && !document.getElementById('fx-top-chonk')) genPill.insertAdjacentHTML('afterbegin', FX_CHONK_SVG);
  const gpuRow1 = document.querySelector('#gpu-tile-1 .gpu-mini-row');
  if (gpuRow1 && !document.getElementById('fx-fan-1')) {
    gpuRow1.insertAdjacentHTML('afterbegin', FX_FAN_SVG.replace('class="px fx-gpu-fan"', 'id="fx-fan-1" class="px fx-gpu-fan"'));
  }
  const gpuLed2 = document.getElementById('gpu-led-2');
  if (gpuLed2 && gpuLed2.parentElement && !document.getElementById('fx-fan-2')) {
    gpuLed2.insertAdjacentHTML('beforebegin', FX_FAN_SVG.replace('class="px fx-gpu-fan"', 'id="fx-fan-2" class="px fx-gpu-fan"'));
  }
  const locTmp = document.getElementById('loc-temp-val');
  if (locTmp && locTmp.parentElement && !document.getElementById('fx-fan-lc')) {
    locTmp.insertAdjacentHTML('beforebegin', FX_FAN_SVG.replace('class="px fx-gpu-fan"', 'id="fx-fan-lc" class="px fx-gpu-fan"'));
  }
  const railSt = document.getElementById('m2-rail-state');
  if (railSt && !document.getElementById('fx-tier-badge')) {
    railSt.insertAdjacentHTML('beforebegin', '<span class="fx-tier-badge" id="fx-tier-badge"></span>');
  }
  const thBox = document.querySelector('.turbo-horiz');
  if (thBox && !document.getElementById('fx-turbo-vu')) {
    thBox.insertAdjacentHTML('beforeend', '<div class="fx-vu-strip" id="fx-turbo-vu" aria-hidden="true">' + '<i></i>'.repeat(10) + '</div>');
  }
  const stageBadge = document.getElementById('run-stage-badge');
  if (stageBadge && !document.getElementById('fx-lc-osc')) {
    stageBadge.insertAdjacentHTML('beforebegin', '<span class="fx-lc-osc" id="fx-lc-osc" aria-hidden="true"><i></i><i></i><i></i><i></i></span>');
  }
  [['view-settings', 'fx-eeprom-set'], ['view-living', 'fx-eeprom-lc']].forEach(([vid, eid]) => {
    const strip = document.querySelector('#' + vid + ' .status-strip');
    if (strip && !document.getElementById(eid)) {
      strip.insertAdjacentHTML('beforeend', `<span class="fx-eeprom" id="${eid}" aria-hidden="true"><span>EEPROM</span><span class="fx-eeprom-trk"><span class="fx-eeprom-fill"></span></span></span>`);
    }
  });
  fxBindTailWheel(document.getElementById('session-log'));
  fxBindTailWheel(document.getElementById('m2-pi-stream'));
  const scaleRow = document.getElementById('scale-sel') && document.getElementById('scale-sel').closest('.cfg-row');
  if (scaleRow && !document.getElementById('cfg-pixelfx-btn')) {
    const note = fxReduced.matches ? 'Hardware retro animations (overrides OS reduced-motion)' : 'Hardware retro pixel animations (0% inference cost)';
    scaleRow.insertAdjacentHTML('afterend',
      `<div class="cfg-row"><div class="cfg-lbl">Pixel FX Animations<small>${note}</small></div>` +
      `<div class="cfg-ctrl"><button class="toggle-sw" id="cfg-pixelfx-btn" onclick="togglePixelFx()">` +
      `<span class="tsw-track ${fxMasterOn ? 'on' : ''}" id="cfg-pixelfx-track"><span class="tsw-knob"></span></span>` +
      `<span id="cfg-pixelfx-state">${fxMasterOn ? 'ON' : 'OFF'}</span></button></div></div>`);
  }
}

function fxUpdateFan(id, fanPct, utilPct, hotC) {
  const f = document.getElementById(id);
  if (!f) return;
  const eff = fanPct > 0 ? fanPct : (utilPct > 12 ? Math.min(85, utilPct * 0.7) : 0);
  const spinning = eff >= 5;
  f.classList.toggle('spin', spinning);
  f.classList.toggle('warm', hotC >= 70 && hotC < 82);
  f.classList.toggle('hot', hotC >= 82);
  if (spinning) {
    const dur = Math.max(0.18, 0.85 - (Math.min(100, eff) / 100) * 0.62);
    f.style.setProperty('--fan-dur', dur.toFixed(2) + 's');
  }
}
)MS_UI_10B";
        s += R"MS_UI_10C(
// Returns the previous value when a known value changed, else undefined. First sight only primes.
let fxSeen = new Map();
let fxSeenDemo = null;
function fxChanged(key, val) {
  if (val === undefined) return undefined;
  const prev = fxSeen.get(key);
  fxSeen.set(key, val);
  return prev !== undefined && prev !== val ? prev : undefined;
}

function fxSwitches() {
  document.querySelectorAll('.tsw-track, .switch-track').forEach((t, i) => {
    const on = t.classList.contains('tsw-track') ? t.classList.contains('on') : !t.classList.contains('off');
    if (fxChanged('sw' + i, on) !== undefined) playFx(t, on ? 'sw-on' : 'sw-off');
  });
}

function fxNewCards(key, names, sel) {
  const prev = fxChanged(key, names === undefined ? undefined : JSON.stringify(names));
  if (prev === undefined) return;
  const old = new Set(JSON.parse(prev));
  const cards = document.querySelectorAll(sel);
  names.forEach((n, i) => { if (!old.has(n)) playFx(cards[i], 'slot'); });
}

// Runs after every render: compares live state with the last snapshot and animates real changes only.
function fxSync() {
  fxBuildWidgets();
  const el = id => document.getElementById(id);
  if (fxSeenDemo !== demoMode) { fxSeen = new Map(); fxSeenDemo = demoMode; }
  const st = demoMode ? null : liveStats;
  const online = demoMode || !!(liveStats || liveHealth);
  if (fxChanged('online', online) === false) playFx(el('top-core-led'), 'led-flash');

  if (demoMode || st) {
    const loras = (st && st.runtime_loras) || [];
    const active = (st && st.active_lora) || '';
    const pin = (liveConfig && liveConfig.config && liveConfig.config.pinned_lora) || '';
    const standby = loras.filter(n => n !== active);
    [active, demoMode ? '' : (pin || standby[0] || '')].forEach((name, i) => {
      if (fxChanged('slot' + (i + 1), name) === undefined) return;
      const fx = name ? 'slot' : 'unseat';
      playFx(document.querySelectorAll('#console-slots .cart-slot')[i], fx);
      playFx(document.querySelectorAll('#m2-slots .slot-pill')[i], fx);
    });
    fxNewCards('shelf', standby, '#shelf-list .shelf-cart');
  }
  const s0On = demoMode ? (opsdcState.enabled && opsdcState.alpha > 0.001) : (liveSlot0.loaded && liveSlot0.alpha > 0.001);
  if (fxChanged('slot0', demoMode || st ? s0On : undefined) !== undefined) {
    playFx(el('slot0-opsdc-bar'), s0On ? 'slot' : 'unseat');
  }

  const mc = !demoMode && liveLiving && liveLiving.memcard_status;
  const cards = mc && Array.isArray(mc.cards) ? mc.cards : [];
  const memPrev = fxChanged('mem', liveLiving && !demoMode ? JSON.stringify(cards.map(c => [c.name, c.status])) : undefined);
  if (memPrev !== undefined) {
    const old = new Map(JSON.parse(memPrev));
    const hit = cards.some(c => /^hit/i.test(c.status || '') && old.has(c.name) && old.get(c.name) !== c.status);
    ['console-mems', 'm2-mem-mini'].forEach(id => playFx(el(id), hit ? 'mem-read' : 'mem-write'));
  }

  const cur = (liveSession && liveSession.current) || {};
  const tps = demoMode ? 296.8 : Number(cur.live_decode_tps || 0);
  const decoding = demoMode || (!!cur.active && cur.phase !== 'prefill' && tps > 0);
  const turbo = demoMode || (decoding && Number(cur.spec_accept_pct || 0) > 0);
  document.querySelectorAll('.turbo-bay, .turbo-horiz').forEach(n => n.toggleAttribute('data-draft', turbo));
  const spEl = el('sparkline');
  if (spEl) {
    spEl.toggleAttribute('data-live', decoding);
    const tier = !decoding ? '' : (tps >= 220 ? 'hyper' : (tps >= 130 ? 'turbo' : 'cruise'));
    if (tier) spEl.dataset.tier = tier; else delete spEl.dataset.tier;
    const tb = el('fx-tier-badge');
    if (tb) {
      tb.textContent = tier === 'hyper' ? 'HYPER' : (tier === 'turbo' ? 'TURBO' : '');
      tb.className = 'fx-tier-badge' + (tier === 'hyper' ? ' hyper' : '');
    }
  }
  const vu = el('fx-turbo-vu');
  if (vu) {
    const lit = decoding ? Math.max(1, Math.min(10, Math.round((tps / 310) * 10))) : 0;
    vu.querySelectorAll('i').forEach((bar, i) => {
      bar.className = i < lit ? (i >= 8 ? 'r' : (i >= 5 ? 'a' : 'g')) : '';
    });
  }

  const tl = demoMode ? null : (liveLiving && liveLiving.training_live_status);
  const tst = String((tl && (tl.status || tl.stage)) || '');
  const training = demoMode ? g4State === 'training' : (!!tst && !/idle|stop|done|finish|complete|fail|error|pause|queue/i.test(tst));
  el('run-stage-badge').toggleAttribute('data-live', training);
  el('g4-state-led').toggleAttribute('data-live', training && t3Target !== 'local');
  const rcrt = document.querySelector('.run-crt');
  if (rcrt) rcrt.toggleAttribute('data-training', training);
  if (fxChanged('stage', liveLiving && !demoMode ? tst + '|' + ((tl && tl.stage) || '') : undefined) !== undefined) {
    playFx(el('run-stage-badge'), 'stamp');
  }
  const corePill = el('top-core-pill');
  if (corePill) corePill.dataset.ekg = !online ? 'off' : ((cur.active || decoding || training) ? 'active' : 'idle');

  const g = demoMode ? { fan_pct: 54, gpu_util_pct: 92, temp_hotspot_c: 78 } : (liveGpu || {});
  const hotC = Math.max(Number(g.temp_hotspot_c || 0), Number(g.temp_edge_c || 0));
  fxUpdateFan('fx-fan-1', Number(g.fan_pct || 0), Number(g.gpu_util_pct || 0), hotC);
  fxUpdateFan('fx-fan-2', Number(g.fan_pct || 0), Number(g.gpu_util_pct || 0), hotC);
  fxUpdateFan('fx-fan-lc', Number(g.fan_pct || 0), Number(g.gpu_util_pct || 0), hotC);

  const chonk = el('fx-top-chonk');
  if (chonk) {
    let mood = 'idle';
    if (hotC >= 85) mood = 'hot';
    else if (cur.active && cur.phase === 'prefill') mood = 'prefill';
    else if (cur.active && cur.phase === 'thinking') mood = 'think';
    else if (decoding && tps >= 220) mood = 'turbo';
    else if (decoding) mood = 'decode';
    else if (training) mood = 'train';
    if (chonk.dataset.mood !== mood) chonk.dataset.mood = mood;
  }

  const stg = demoMode ? null : (liveLiving && liveLiving.staging_status);
  [['lc-sessions', 'sessions'], ['lc-gold', 'gold_episodes'], ['lc-fixes', 'mistake_fix_pairs'], ['lc-parquet', 'parquet_mb']].forEach(([id, k]) => {
    if (fxChanged(id, stg ? stg[k] : undefined) !== undefined) playFx(el(id).parentElement, 'glint');
  });
  fxSwitches();
  if (fxTailPaused.size > 0) {
    document.querySelectorAll('.blk-tail[data-bkey]').forEach(t => {
      if (!t.classList.contains('blk-expanded') && fxTailPaused.has(t.dataset.bkey)) {
        t.scrollTop = fxTailPaused.get(t.dataset.bkey);
      }
    });
  }
}

// Success feedback for the SETTINGS and LIVING CORE status strips.
function fxSaved(toastId, viewId) {
  playFx(document.getElementById(toastId), 'stamp');
  playFx(document.querySelector('#' + viewId + ' .led'), 'led-flash');
  const ee = document.getElementById(viewId === 'view-living' ? 'fx-eeprom-lc' : 'fx-eeprom-set');
  if (ee) playFx(ee, 'eeprom');
}

// F8 Same-Tab Channel Flip + F10 SMPTE NO SIGNAL state for Core Bay
let fxCoreWasOffline = false;
let fxCoreReconnTimer = null;
function fxSyncCoreOffline(isOffline) {
  const bay = document.querySelector('.core-bay');
  if (!bay) return;
  let ov = document.getElementById('core-smpte-overlay');
  if (!ov) {
    ov = document.createElement('div');
    ov.id = 'core-smpte-overlay';
    ov.className = 'core-smpte-overlay';
    ov.hidden = true;
    ov.innerHTML =
      '<div class="smpte-top"><div style="background:#b4b4b4"></div><div style="background:#c4c41e"></div><div style="background:#1ec4c4"></div><div style="background:#1ec41e"></div><div style="background:#c41ec4"></div><div style="background:#c41e1e"></div><div style="background:#1e1ec4"></div></div>' +
      '<div class="smpte-bot"><div style="background:#1e1ec4"></div><div style="background:#111"></div><div style="background:#c41ec4"></div><div style="background:#111"></div><div style="background:#1ec4c4"></div><div style="background:#111"></div><div style="background:#b4b4b4"></div></div>' +
      '<div class="smpte-badge">NO SIGNAL</div>';
    bay.appendChild(ov);
  }
  ov.hidden = !isOffline;
  if (isOffline) {
    fxCoreWasOffline = true;
    bay.classList.remove('is-reconnected');
  } else if (fxCoreWasOffline) {
    fxCoreWasOffline = false;
    bay.classList.remove('is-reconnected');
    void bay.offsetWidth;
    bay.classList.add('is-reconnected');
    clearTimeout(fxCoreReconnTimer);
    fxCoreReconnTimer = setTimeout(() => bay.classList.remove('is-reconnected'), 420);
  }
}
function fxNavigateSameTab(href) {
  if (!href) return;
  if (document.body.classList.contains('no-pixel-fx')) { window.location.href = href; return; }
  let ov = document.getElementById('ch-flip-overlay');
  if (!ov) {
    ov = document.createElement('div');
    ov.id = 'ch-flip-overlay';
    ov.className = 'ch-flip-overlay';
    ov.innerHTML = '<div class="ch-flip-noise"></div><div class="ch-flip-line"></div>';
    document.body.appendChild(ov);
  }
  ov.hidden = false;
  setTimeout(() => { window.location.href = href; }, 135);
}

// Runs after the inline onclick handlers, which may already have replaced the clicked button.
document.addEventListener('click', ev => {
  fxSwitches();
  const hit = ev.target.closest && ev.target.closest('.seg-select button, .mode-toggle button, .preview-switch button, .prov-toggle button, .sn-tab, .pin-toggle, .cap-btn, .sf-toggle, .job-card');
  if (!hit || hit.disabled) return;
  const isCard = hit.classList.contains('job-card');
  const live = hit.isConnected ? hit
    : (isCard && Array.from(document.querySelectorAll('.job-card')).find(b => b.getAttribute('onclick') === hit.getAttribute('onclick')));
  playFx(live, isCard ? 'slot' : 'detent');
});

)MS_UI_10C";
        s += R"MS_UI_11(function cycleUiScale() {
  const cur = String(uiCfg.uiScale || 'auto');
  const idx = SCALE_CYCLE.indexOf(cur);
  setUiScale(SCALE_CYCLE[(idx + 1) % SCALE_CYCLE.length]);
}
window.addEventListener('resize', applyUiScale);

// ---------- Live & Demo State ----------
let demoMode = false;
let liveHealth = null;
let liveStats = null;
let liveClm = null;
let liveSession = null;
let liveLiving = null;
let liveConfig = null;
let liveLedger = null;
let liveGpu = null;
let activeTurnSeq = 0;
let selectedSlotSeq = 0;
let sseAbort = null;
let sseEs = null;
let sseRetryTimer = null;
let sseConnected = false;
let lastSeqCursor = 0;
let lastTraceCursor = 0;
let spillPreviewTimer = null;
let pollTimer = null;
let lastPollMs = 0;
let peakTps = 0;
const sparkHist = [];
let pwrOn = true;
let opsdcState = { enabled: true, alpha: 1.00, savedAlpha: 1.00 };
let liveSlot0 = { loaded: false, name: '', alpha: 0.0, vram_mib: 0.0, savedAlpha: 1.0 };
let slot0Busy = false;
let slot0SliderTimer = null;
let liveStudioUrl = 'http://127.0.0.1:4482';
let studioOnline = false;
let studioProbeInFlight = false;
let demoDecensor = { loaded: true, enabled: false, map_name: 'nemochonk_decensor_map.safetensors', hotspots: 19, rank: 2, vram_kib: 240.0, strength_scale: 1.0, think_strength: 1.0, answer_strength: 1.2 };
let decensorBusy = false;
let slot2Pinned = false;
let curTab = 'console';
let monMode = 'monitor'; // 'monitor' | 'chat'
let m2Mode = 'monitor';
let curSnippet = 'pi';
let chatHistory = [];
let chatAbort = null;
let chatStreaming = false;

// Tab 3 state
let t3Target = 'local'; // default sovereign local unless live status indicates remote training
let remoteProvider = 'g4';
let g4State = 'stopped';
let ckptStale = false;
let enginePaused = false;
let tailExpanded = false;
let hardCap = 40;
let autoStop = true;
let autoImport = true;
let selectedG4Preset = 'slot1_dt';
let selectedLocalPreset = 'passive';
let selectedLocalExcl = 'late_loc';
let mtpHealedPreview = false;
let userPickedTarget = false;

const DEMO_SHELF = [
  { id:'ui',      name:'Pure UI / Visual',   tier:'S · 18M · 0 Loops',        hits:38, state:'AUTO',    color:'#c63737', icon:'grid' },
  { id:'cad',     name:'Pure 3D CAD',        tier:'S+ 9.2M → M 26.9M @ 3b',   hits:12, state:'AUTO',    color:'#d99a26', icon:'cube' },
  { id:'trellis', name:'TRELLIS.2-4B',       tier:'EXT HIP · Organic 3D Swap',hits:4,  state:'EXT-HIP', color:'#6b4fa0', icon:'loop' }
];
const DEMO_CLMS = [
  { id:'cpp', name:'megaslot-cpp.clm', hit:'84%', warm:296.8, acc:77.3 },
  { id:'erp', name:'dotnet-erp.clm',   hit:'79%', warm:284.2, acc:74.5 },
  { id:'rui', name:'react-ui.clm',     hit:'76%', warm:276.6, acc:72.0 },
  { id:'de',  name:'de-tech.clm',      hit:'73%', warm:268.4, acc:69.8 }
];
const DEMO_SPARK = [190,215,248,270,295,288,312,330,318,302,291,340,368,407,385,350,310,285,296,304,315,298,289,296,302,318,310,294,288,295,297,297];

const LOCAL_PARALLEL = [
  { id:'passive', name:'Passive Capture',   sub:'0 W · pi/IDE/CLI',     cost:'0 MiB · 0 €' },
  { id:'harvest', name:'Kurz-Harvest 90m',  sub:'GPU-IDLE-GUARD',       cost:'0 CU · idle' },
  { id:'triage',  name:'3-Lane Triage',     sub:'A/B/C CPU router',     cost:'CPU router' },
  { id:'memcard', name:'MemCard V2.5',      sub:'BM25F+Lock+blink+bek', cost:'0 MiB · 10-30ms' },
  { id:'canary',  name:'Canary-64 + BPB',   sub:'20s Git-Diff BPB',     cost:'64/64 · 0 €' }
];
const LOCAL_EXCL_JOBS = [
  { id:'late_loc',  name:'Late-Blocks Δ_t (27..39)',    sub:'6.4 GiB · 0 PCIe · seq 2048',     cost:'6.4 GiB · ~20-35m · 0 €', title:'Late-Blocks-Only Δ_t (Blocks 27..39 · 6.4 GiB · 0 PCIe · 0 €)', step:'42 / 120', eta:'~24m', tps:'1,840 tok/s', lr:'1.5e-5' },
  { id:'full_loc',  name:'Full-Site Δ_t / Slot 2',      sub:'Triton 3.6+ Autotune · seq 2048', cost:'~21-22 GiB · 70-95m · 0 €',title:'Full-Site Streaming Δ_t / Slot 2 (~21-22 GiB · Triton 3.6+ · 0 €)', step:'36 / 180', eta:'~78m', tps:'940 tok/s', lr:'1.5e-5' },
  { id:'mtp_loc',   name:'FastMTP Heal (Cached)',       sub:'1.5 MiB LoRA · Cached Hiddens',   cost:'~3-15m · 0 €',            title:'Local FastMTP Heal (Cached Hiddens · 1.5 MiB MTP-LoRA · 0 €)', step:'18 / 60', eta:'~6m', tps:'6,200 tok/s', lr:'5.0e-5' }
];
const G4_LIVING_PRESETS = [
  { id:'slot1_dt',  name:'Slot 1 Δ_t Pure Thinking',    sub:'~20m (vs ~2–4h loc)', cost:'~18 CU',     cap:40 },
  { id:'slot2_dom', name:'Slot 2 Software/UI/3D',       sub:'~35m (vs ~1.5–3h)',   cost:'~35–55 CU',  cap:60 },
  { id:'mtp_heal',  name:'FastMTP Heal',                sub:'1.5 MiB MTP-LoRA',    cost:'~12–34 CU',  cap:40 },
  { id:'v7_consol', name:'Core v7 Consolidation 50K',   sub:'Quarterly merge',     cost:'~180 CU',    cap:200 }
];
const G4_FORGE_PRESETS = [
  { id:'stage0_reap', name:'Stage 0 REAP/REAM',         sub:'Expert prune forge', cost:'Cap 40 CU',      cap:40 },
  { id:'exl3_quant',  name:'EXL3 Quant 2.5 bpw',        sub:'Hessian-aware pack', cost:'~140 CU',        cap:160 },
  { id:'opd_ph1',     name:'OPD Ph.1 Recovery',         sub:'On-policy recovery', cost:'25 Pilot / +60', cap:60 },
  { id:'opsdc_ph2',   name:'OPSDC Ph.2 Concise CoT',    sub:'Concise thinking',   cost:'45 CU',          cap:45 }
];
const G4_RUN_DATA = {
  slot1_dt:    { title:'Slot 1 Δ_t Pure Thinking v5 — SDFT + 40% Anchor-Replay', stage:'STAGE: TRAIN · DEMO', step:'112 / 180', eta:'11m', tps:'4,820 tok/s', lr:'1.5e-5', loss:[0.89,0.82,0.76,0.71,0.66,0.62,0.58,0.55,0.52,0.50,0.48,0.46,0.445,0.432,0.424,0.418], kl:[0.004,0.005,0.006,0.007,0.008,0.0085,0.009,0.0095,0.010,0.010,0.0105,0.0108,0.011,0.0112,0.0111,0.011] },
  slot2_dom:   { title:'Slot 2 Software+Agentic v3 — Focused Diff Replay',       stage:'STAGE: READY',        step:'0 / 240',   eta:'26m', tps:'4,410 tok/s', lr:'2.0e-5', loss:[0.94,0.88,0.81,0.75,0.70,0.66,0.62,0.59,0.56,0.53,0.51,0.49,0.48,0.465,0.455,0.448], kl:[0.003,0.004,0.005,0.006,0.007,0.007,0.008,0.008,0.009,0.009,0.0095,0.010,0.010,0.0102,0.010,0.010] },
  mtp_heal:    { title:'FastMTP Head-Heal — 1.5 MiB LoRA Recalibration',         stage:'STAGE: READY',        step:'0 / 60',    eta:'4m',  tps:'6,150 tok/s', lr:'5.0e-5', loss:[0.62,0.56,0.51,0.47,0.43,0.40,0.38,0.36,0.35,0.34,0.33,0.325,0.32,0.318,0.315,0.312], kl:[0.002,0.003,0.003,0.004,0.004,0.0045,0.005,0.005,0.0055,0.006,0.006,0.0062,0.006,0.0061,0.006,0.006] },
  v7_consol:   { title:'Core v7 Quarterly Consolidation (50K Gold Episodes)',    stage:'STAGE: LOCKED (25%)', step:'12.5K / 50K', eta:'~8w', tps:'—', lr:'8.0e-6', loss:[0.85,0.79,0.74,0.70,0.65,0.61,0.57,0.54,0.51,0.48,0.46,0.44,0.42,0.40,0.39,0.38], kl:[0.005,0.006,0.007,0.008,0.008,0.009,0.009,0.010,0.010,0.010,0.010,0.010,0.011,0.011,0.011,0.011] },
  stage0_reap: { title:'Core v6 Forge · Stage 0 REAP/REAM Expert Pruning',       stage:'STAGE: READY',        step:'0 / 120',   eta:'18m', tps:'3,980 tok/s', lr:'1.0e-5', loss:[0.92,0.86,0.80,0.76,0.72,0.69,0.66,0.63,0.61,0.59,0.57,0.55,0.54,0.53,0.52,0.51], kl:[0.004,0.005,0.006,0.007,0.007,0.008,0.0085,0.009,0.0095,0.010,0.0105,0.011,0.0115,0.012,0.012,0.012] },
  exl3_quant:  { title:'Core v6 Forge · EXL3 Quant 2.5 bpw Hessian Calibration', stage:'STAGE: READY',        step:'0 / 320',   eta:'52m', tps:'2,640 tok/s', lr:'—',      loss:[0.74,0.70,0.66,0.63,0.60,0.58,0.56,0.54,0.52,0.51,0.495,0.485,0.478,0.472,0.468,0.465], kl:[0.006,0.007,0.008,0.009,0.0095,0.010,0.010,0.0105,0.011,0.011,0.0112,0.0114,0.0115,0.0115,0.0114,0.0112] },
  opd_ph1:     { title:'Core v6 Forge · OPD Ph.1 Recovery (25 CU Pilot / +60)',  stage:'STAGE: READY',        step:'0 / 160',   eta:'21m', tps:'4,220 tok/s', lr:'1.2e-5', loss:[0.96,0.89,0.82,0.76,0.71,0.66,0.61,0.57,0.54,0.51,0.49,0.47,0.455,0.442,0.432,0.425], kl:[0.004,0.005,0.006,0.007,0.008,0.0085,0.009,0.009,0.0095,0.010,0.0102,0.0105,0.0105,0.0108,0.0108,0.0107] },
  opsdc_ph2:   { title:'Core v6 Forge · OPSDC Ph.2 Concise CoT Distillation',    stage:'STAGE: READY',        step:'0 / 200',   eta:'29m', tps:'4,540 tok/s', lr:'1.5e-5', loss:[0.88,0.81,0.75,0.70,0.65,0.61,0.57,0.53,0.50,0.475,0.455,0.44,0.428,0.42,0.415,0.41], kl:[0.003,0.004,0.005,0.006,0.0065,0.007,0.0075,0.008,0.0085,0.009,0.0092,0.0095,0.0098,0.010,0.010,0.0098] }
};

function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  if (uiCfg.apiKey && uiCfg.apiKey.trim()) h['Authorization'] = 'Bearer ' + uiCfg.apiKey.trim();
  return h;
}
let toastHoldUntil = 0;
let lcToastHoldUntil = 0;
let setToastHoldUntil = 0;
const openThinkKeys = new Set();
const closedThinkKeys = new Set();
const expandedBlockKeys = new Set();
let autoScroll = true;
try {
  const savedAs = localStorage.getItem('ms_autoscroll');
  if (savedAs === '0') autoScroll = false;
} catch (_) {}
let autoScrollPaused = false;

function countTextLines(txt) {
  if (!txt) return 0;
  return String(txt).split('\n').length;
}
function isBlockExpanded(bkey) {
  return expandedBlockKeys.has(bkey);
}
function renderAutoScrollButtons() {
  const cls = !autoScroll ? 'off' : (autoScrollPaused ? 'paused' : 'on');
  const txt = !autoScroll ? '↓ AUTO: OFF' : (autoScrollPaused ? '↓ PAUSED' : '↓ AUTO: ON');
  const tip = !autoScroll
    ? 'Auto-scroll OFF (click to enable and jump to bottom)'
    : (autoScrollPaused ? 'Auto-scroll paused (scrolled up — click to jump to bottom and resume)' : 'Auto-scroll ON (click to disable)');
  ['btn-autoscroll-1', 'btn-autoscroll-2'].forEach(id => {
    const b = document.getElementById(id);
    if (!b) return;
    b.className = 'ctl-btn autoscroll-btn ' + cls;
    b.textContent = txt;
    b.title = tip;
  });
}
function applyAutoScroll(el) {
  if (!el || !autoScroll || autoScrollPaused || el.clientHeight <= 0) return;
  el.scrollTop = el.scrollHeight;
}
function toggleAutoScroll() {
  if (autoScroll && autoScrollPaused) {
    autoScrollPaused = false;
    try { localStorage.setItem('ms_autoscroll', '1'); } catch (_) {}
  } else {
    autoScroll = !autoScroll;
    autoScrollPaused = false;
    try { localStorage.setItem('ms_autoscroll', autoScroll ? '1' : '0'); } catch (_) {}
  }
  renderAutoScrollButtons();
  if (autoScroll) {
    applyAutoScroll(document.getElementById('session-log'));
    applyAutoScroll(document.getElementById('m2-pi-stream'));
  }
}
function bindAutoScrollListener(el) {
  if (!el || el.dataset.asBound === '1') return;
  el.dataset.asBound = '1';
  el.addEventListener('scroll', () => {
    if (!autoScroll || el.clientHeight <= 0) return;
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (el.scrollHeight > el.clientHeight + 4 && dist > 36) {
      if (!autoScrollPaused) { autoScrollPaused = true; renderAutoScrollButtons(); }
    } else if (autoScrollPaused && dist <= 24) {
      autoScrollPaused = false;
      renderAutoScrollButtons();
    }
  }, { passive: true });
}
function syncBlockTailState(root) {
  if (!root) return;
  const btns = new Map();
  root.querySelectorAll('.blk-toggle-btn[data-bkey]').forEach(btn => btns.set(btn.dataset.bkey, btn));
  root.querySelectorAll('.blk-tail[data-bkey]').forEach(tail => {
    const bkey = tail.dataset.bkey;
    const exp = isBlockExpanded(bkey);
    tail.classList.toggle('blk-expanded', exp);
    const btn = btns.get(bkey);
    if (btn) {
      const overflows = tail.clientHeight > 0 && (tail.scrollHeight > tail.clientHeight + 2);
      const showBtn = exp || overflows || btn.dataset.forceShow === '1';
      btn.style.display = showBtn ? 'inline-flex' : 'none';
      const lines = Number(tail.dataset.lines || 0);
      btn.classList.toggle('expanded', exp);
      btn.textContent = exp ? '[- 3L]' : (lines > 3 ? `[+ EXPAND · ${lines}L]` : '[+ EXPAND]');
    }
    if (!exp && tail.clientHeight > 0) {
      tail.scrollTop = tail.scrollHeight;
    }
  });
}
function toggleBlockExpand(bkey, detKey) {
  if (!bkey) return;
  const nowExp = !expandedBlockKeys.has(bkey);
  if (nowExp) {
    expandedBlockKeys.add(bkey);
    if (detKey) { openThinkKeys.add(detKey); closedThinkKeys.delete(detKey); }
  } else {
    expandedBlockKeys.delete(bkey);
  }
  document.querySelectorAll('.session-log, .pi-stream').forEach(root => {
    if (detKey && nowExp) {
      root.querySelectorAll('details.think-box').forEach(det => {
        if (det.dataset.tkey === detKey && !det.open) det.open = true;
      });
    }
    syncBlockTailState(root);
  });
}
function bindBlockToggleHandlers(root) {
  if (!root) return;
  root.querySelectorAll('.blk-toggle-btn[data-bkey]').forEach(btn => {
    if (btn.dataset.bkeyBound === '1') return;
    btn.dataset.bkeyBound = '1';
    btn.addEventListener('click', ev => {
      ev.preventDefault();
      ev.stopPropagation();
      toggleBlockExpand(btn.dataset.bkey, btn.dataset.tkey || '');
    });
  });
}
function bindThinkSummaryHandlers(root) {
  if (!root) return;
  root.querySelectorAll('details.think-box > summary').forEach(sum => {
    if (sum.dataset.thinkBound === '1') return;
    sum.dataset.thinkBound = '1';
    sum.addEventListener('click', ev => {
      if (ev.target && ev.target.closest && ev.target.closest('.blk-toggle-btn')) return;
      const det = sum.parentElement;
      const key = det && det.dataset ? det.dataset.tkey : '';
      if (!det || !key) return;
      // Click fires before the browser toggles det.open, so !det.open is the user's intended state.
      if (!det.open) { openThinkKeys.add(key); closedThinkKeys.delete(key); }
      else { closedThinkKeys.add(key); openThinkKeys.delete(key); }
      setTimeout(() => syncBlockTailState(root), 0);
    });
  });
}
function isThinkOpen(key, defaultOpen) {
  if (openThinkKeys.has(key)) return true;
  if (closedThinkKeys.has(key)) return false;
  return !!defaultOpen;
}
function toast(m, holdMs = 0) {
  const now = Date.now();
  if (holdMs > 0) toastHoldUntil = now + holdMs;
  else if (now < toastHoldUntil) return;
  const el = document.getElementById('status-msg');
  if (el) el.textContent = m;
}
function lcToast(m, holdMs = 0) {
  const now = Date.now();
)MS_UI_11";
        s += R"MS_UI_12(  if (holdMs > 0) lcToastHoldUntil = now + holdMs;
  else if (now < lcToastHoldUntil) return;
  const el = document.getElementById('lc-toast');
  if (el) el.textContent = m;
}
function setToast(m, holdMs = 5000) {
  const now = Date.now();
  if (holdMs > 0) setToastHoldUntil = now + holdMs;
  else if (now < setToastHoldUntil) return;
  const el = document.getElementById('set-toast');
  if (el) el.textContent = m;
}

function setTab(name) {
  curTab = (['console','monitor2','living','settings'].includes(name)) ? name : 'console';
  document.querySelectorAll('.hw-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === curTab));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + curTab));
  try { history.replaceState(null, '', '#' + curTab); } catch (_) {}
  renderAll();
}

function toggleDemoMode() {
  demoMode = !demoMode;
  const b = document.getElementById('btn-demo-toggle');
  if (b) { b.classList.toggle('on', demoMode); b.textContent = demoMode ? 'DEMO PREVIEW: ON' : 'DEMO PREVIEW'; }
  if (demoMode && !userPickedTarget) { t3Target = 'g4'; g4State = 'training'; }
  toast(demoMode ? 'DEMO PREVIEW enabled — showing sample telemetry' : 'LIVE MODE active — reading real server APIs');
  renderAll();
}

function getDecensorState() {
  if (demoMode) return demoDecensor;
  if (liveStats && liveStats.decensor && typeof liveStats.decensor === 'object') return liveStats.decensor;
  return { loaded: false, enabled: false, map_name: '', hotspots: 0, rank: 0, vram_kib: 0, strength_scale: 0, think_strength: 0, answer_strength: 0 };
}

function renderDecensorSwitch() {
  const d = getDecensorState();
  const row = document.getElementById('decensor-dip-row');
  const led = document.getElementById('dec-led');
  const lbl = document.getElementById('dec-lbl');
  const trk = document.getElementById('dec-track');
  const meta = document.getElementById('dec-meta');
  const m2p = document.getElementById('m2-dec-pill');
  if (row && led && lbl && trk && meta) {
    const loaded = !!d.loaded;
    const on = loaded && !!d.enabled;
    row.className = 'dip-row' + (on ? ' on' : (!loaded ? ' unavail' : ''));
    led.className = 'led' + (on ? ' a' : '');
    trk.className = 'switch-track' + (on ? '' : ' off');
    if (!loaded) {
      lbl.textContent = 'DECENSOR';
      meta.textContent = 'NO MAP';
      row.title = 'No --decensor map loaded. Launch megaslot-serve with --decensor <map.safetensors> (0 Core weight edits, 0 Cartridge slots).';
    } else if (on) {
      lbl.textContent = 'DECENSOR';
      meta.textContent = `ON · ${Number(d.think_strength||0).toFixed(1)}/${Number(d.answer_strength||0).toFixed(1)}`;
      row.title = `Runtime Decensor ACTIVE (${d.map_name || 'map'} · ${Math.round(d.vram_kib||240)} KiB · ${d.hotspots||0} blocks · 0 Core weight edits)`;
    } else {
      lbl.textContent = 'DECENSOR';
      meta.textContent = 'OFF · BASE';
      row.title = `Runtime Decensor STANDBY (${d.map_name || 'map'} · ${Math.round(d.vram_kib||240)} KiB) — Core behaves bit-exact as clean Base. Click to toggle ON.`;
    }
  }
  if (m2p) m2p.style.display = (d.loaded && d.enabled) ? 'inline-block' : 'none';

  const sMap = document.getElementById('set-dec-map');
  const sTrk = document.getElementById('set-dec-track');
  const sSt = document.getElementById('set-dec-state');
  const sTh = document.getElementById('set-dec-th-slider');
  const sAn = document.getElementById('set-dec-an-slider');
  const dTh = document.getElementById('dc-th');
  const dAn = document.getElementById('dc-an');
  if (sMap) {
    sMap.textContent = d.loaded
      ? `Map: ${d.map_name || 'loaded'} (${Math.round(d.vram_kib||0)} KiB · ${d.hotspots||0} blk · rank ${d.rank||0})`
      : 'Not loaded (pass --decensor <map.safetensors>)';
  }
  if (sTrk) sTrk.className = 'tsw-track' + (d.loaded && d.enabled ? ' on' : '');
  if (sSt) sSt.textContent = d.loaded ? (d.enabled ? 'ON' : 'OFF') : 'N/A';
  if (sTh && sTh !== document.activeElement) {
    const tv = Math.round(Math.min(2, Math.max(0, Number(d.think_strength || 0))) * 100);
    sTh.value = String(tv);
    sTh.disabled = !d.loaded;
    if (dTh) dTh.textContent = (tv / 100).toFixed(2);
  }
  if (sAn && sAn !== document.activeElement) {
    const av = Math.round(Math.min(2, Math.max(0, Number(d.answer_strength || 0))) * 100);
    sAn.value = String(av);
    sAn.disabled = !d.loaded;
    if (dAn) dAn.textContent = (av / 100).toFixed(2);
  }
}

async function applyDecensorUpdate(payload) {
  if (demoMode) {
    if (typeof payload.enabled === 'boolean') demoDecensor.enabled = payload.enabled;
    if (typeof payload.think_strength === 'number') demoDecensor.think_strength = payload.think_strength;
    if (typeof payload.answer_strength === 'number') demoDecensor.answer_strength = payload.answer_strength;
    const msg = demoDecensor.enabled
      ? `DECENSOR ON (Demo · ${demoDecensor.think_strength.toFixed(2)}/${demoDecensor.answer_strength.toFixed(2)} · 240 KiB · 0 Core edits)`
      : 'DECENSOR OFF (Demo · Clean Base · bit-exact zero-op)';
    toast(msg, 5000); setToast(msg, 5000);
    renderDecensorSwitch();
    return;
  }
  const cur = getDecensorState();
  if (!cur.loaded) {
    const msg = 'No --decensor map loaded — start megaslot-serve with --decensor <map.safetensors>';
    toast(msg, 5000); setToast(msg, 5000);
    return;
  }
  if (decensorBusy) return;
  decensorBusy = true;
  try {
    const resp = await fetch('/api/decensor', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload)
    });
    const j = await resp.json().catch(() => ({}));
    if (!resp.ok || !j.ok) {
      const em = `DECENSOR toggle failed (HTTP ${resp.status}): ${j.error || 'error'}`;
      toast(em, 5000); setToast(em, 5000);
      return;
    }
    if (liveStats && j.decensor) liveStats.decensor = j.decensor;
    const d = j.decensor || getDecensorState();
    const okm = d.enabled
      ? `DECENSOR ON (${Number(d.think_strength).toFixed(2)}/${Number(d.answer_strength).toFixed(2)} · ${Math.round(d.vram_kib)} KiB · prefix isolated)`
      : 'Decensor off';
    toast(okm, 5000); setToast(okm, 5000);
    renderDecensorSwitch();
  } catch (e) {
    toast('DECENSOR request error: ' + e.message, 5000);
    setToast('DECENSOR request error: ' + e.message, 5000);
  } finally {
    decensorBusy = false;
  }
}

function toggleDecensorMain() {
  const cur = getDecensorState();
  applyDecensorUpdate({ enabled: !cur.enabled });
}

function updateDecensorSliders() {
  const sTh = document.getElementById('set-dec-th-slider');
  const sAn = document.getElementById('set-dec-an-slider');
  const th = sTh ? Number(sTh.value) / 100 : 1.0;
  const an = sAn ? Number(sAn.value) / 100 : 1.2;
  applyDecensorUpdate({ enabled: (th > 0 || an > 0), think_strength: th, answer_strength: an });
}

async function applySlot0Update(payload, prevAlpha) {
  if (slot0Busy) return;
  slot0Busy = true;
  try {
    const resp = await fetch('/api/slot0', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload)
    });
    const j = await resp.json().catch(() => ({}));
    if (!resp.ok || !j.ok) {
      if (typeof prevAlpha === 'number') liveSlot0.alpha = prevAlpha;
      const em = resp.status === 409
        ? 'Engine is busy. Try again.'
        : `SLOT 0 update failed (HTTP ${resp.status}): ${j.error || 'error'}`;
      toast(em, 5000); setToast(em, 5000);
      renderSlotsAndShelves(); renderOpsdcControls();
      return;
    }
    if (j.slot0) {
      liveSlot0.loaded = !!j.slot0.loaded;
      liveSlot0.name = j.slot0.name || '';
      liveSlot0.alpha = Number(j.slot0.alpha || 0);
      liveSlot0.vram_mib = Number(j.slot0.vram_mib || 0);
      if (liveSlot0.alpha > 0.001) liveSlot0.savedAlpha = liveSlot0.alpha;
    }
    const okm = liveSlot0.alpha > 0.001
      ? `Slot 0 on · ${liveSlot0.alpha.toFixed(2)}`
      : 'SLOT 0 OPSDC OFF (α₀=0.00 · bit-exact Base parity)';
    toast(okm, 5000); setToast(okm, 5000);
    renderSlotsAndShelves(); renderOpsdcControls();
  } catch (e) {
    if (typeof prevAlpha === 'number') liveSlot0.alpha = prevAlpha;
    toast('SLOT 0 request error: ' + e.message, 5000);
    setToast('SLOT 0 request error: ' + e.message, 5000);
    renderSlotsAndShelves(); renderOpsdcControls();
  } finally {
    slot0Busy = false;
  }
}

function toggleOpsdcSlot0() {
  if (demoMode) {
    if (opsdcState.enabled && opsdcState.alpha > 0) {
      opsdcState.savedAlpha = opsdcState.alpha;
      opsdcState.enabled = false;
      opsdcState.alpha = 0.0;
    } else {
      opsdcState.enabled = true;
      opsdcState.alpha = opsdcState.savedAlpha > 0 ? opsdcState.savedAlpha : 1.0;
    }
    const msg = opsdcState.enabled
      ? `SLOT 0 OPSDC ON (Typ S · 12.4 MiB · α₀=${opsdcState.alpha.toFixed(2)} · Concise low)`
      : 'SLOT 0 OPSDC OFF (α₀=0.00 · Original Core_0 low verbosity)';
    toast(msg, 5000); setToast(msg, 5000);
    renderSlotsAndShelves();
    renderOpsdcControls();
    return;
  }
  if (!liveSlot0.loaded) {
    toast('No --lora-slot0 adapter loaded', 3500);
    return;
  }
  const prev = liveSlot0.alpha;
  const turningOff = prev > 0.001;
  const nextAlpha = turningOff ? 0.0 : (liveSlot0.savedAlpha > 0.001 ? liveSlot0.savedAlpha : 1.0);
  if (turningOff) liveSlot0.savedAlpha = prev;
  liveSlot0.alpha = nextAlpha;
  renderSlotsAndShelves();
  renderOpsdcControls();
  applySlot0Update({ enabled: !turningOff, alpha: nextAlpha }, prev);
}

function setOpsdcAlpha(val) {
  const a = Math.min(1.15, Math.max(0.0, Number(val) || 0.0));
  if (demoMode) {
    opsdcState.alpha = a;
    opsdcState.enabled = a > 0.001;
    if (opsdcState.enabled) opsdcState.savedAlpha = a;
    renderSlotsAndShelves();
    renderOpsdcControls();
    return;
  }
  if (!liveSlot0.loaded) return;
  const prev = liveSlot0.alpha;
  liveSlot0.alpha = a;
  if (a > 0.001) liveSlot0.savedAlpha = a;
  renderSlotsAndShelves();
  renderOpsdcControls();
  if (slot0SliderTimer) clearTimeout(slot0SliderTimer);
  slot0SliderTimer = setTimeout(() => {
    slot0SliderTimer = null;
    applySlot0Update({ alpha: a }, prev);
  }, 120);
}

function renderOpsdcControls() {
  const wired = demoMode || liveSlot0.loaded;
  const curAlpha = demoMode ? opsdcState.alpha : liveSlot0.alpha;
  const on = wired && (demoMode ? (opsdcState.enabled && opsdcState.alpha > 0.001) : (liveSlot0.alpha > 0.001));
  const aStr = curAlpha.toFixed(2);
  const tg = document.getElementById('set-opsdc-toggle');
  const trk = document.getElementById('set-opsdc-track');
  const st = document.getElementById('set-opsdc-state');
  const sl = document.getElementById('set-opsdc-slider');
  const vl = document.getElementById('set-opsdc-val');
  const m2 = document.getElementById('m2-opsdc-pill');
  const lc = document.getElementById('lc-slot0-pill');
  if (tg) {
    tg.disabled = !wired;
    tg.title = wired
      ? (demoMode ? 'Toggle Slot 0 OPSDC demo preview' : 'Toggle live Slot 0 OPSDC (/api/slot0)')
      : 'No --lora-slot0 adapter loaded at startup';
  }
  if (trk) trk.className = 'tsw-track' + (on ? ' on' : '');
  if (st) st.textContent = wired ? (on ? 'ON' : 'OFF') : 'NO ADAPTER';
  if (sl) {
    sl.disabled = !wired;
    if (sl !== document.activeElement) sl.value = String(Math.round(curAlpha * 100));
  }
  if (vl) vl.textContent = wired ? aStr : '—';
  if (m2) {
    m2.style.display = on ? 'inline-block' : 'none';
    m2.textContent = 'S0 α' + curAlpha.toFixed(1);
  }
  if (lc) lc.textContent = wired ? (on ? ('α₀ ' + aStr) : 'OFF') : 'NO ADAPTER';
}

function togglePwr() {
  pwrOn = !pwrOn;
  document.getElementById('pwr-track').classList.toggle('off', !pwrOn);
  document.getElementById('pwr-lbl').textContent = pwrOn ? 'PWR ON' : 'STANDBY';
  document.getElementById('pwr-led').className = pwrOn ? 'led g' : 'led a';
  document.getElementById('core-led').className = pwrOn ? 'led g' : 'led a';
  toast(pwrOn ? 'Core Bay PWR ON' : 'Standby visual toggle only — engine stays warm in VRAM', 5000);
}
function togglePin() {
  if (demoMode) { slot2Pinned = !slot2Pinned; renderAll(); return; }
  const loras = (liveStats && Array.isArray(liveStats.runtime_loras)) ? liveStats.runtime_loras : [];
  const activeLora = (liveStats && liveStats.active_lora) || '';
  const curPin = (liveConfig && liveConfig.config && liveConfig.config.pinned_lora) || '';
  if (curPin) {
    postLiveConfig({ pinned_lora: '' }, 'pinned=none');
    return;
  }
  const standby = loras.filter(n => n !== activeLora);
  const target = standby[0] || loras[0] || '';
  if (!target) { setToast('No runtime LoRAs loaded to pin', 4000); return; }
  postLiveConfig({ pinned_lora: target }, 'pinned=' + target);
}
function toggleCircuitBreaker(el) {
  if (!el) return;
  const name = el.dataset.cb || '';
  const cur = el.title || (name + ' status');
  toast(cur, 5000);
}
function toggleTailLog() { tailExpanded = !tailExpanded; renderTab3(); }
function updateBundleModalMeta() {
  const el = document.getElementById('bundle-meta-chip');
  if (!el) return;
  if (demoMode) {
    el.innerHTML = 'DEMO PREVIEW · FILE: <b>staging_ready.parquet</b> · 888 episodes · 84.2 MiB<br>SHA-256: <b class="g">9f4e2a8c71d0b5e3...4c18a9d2f7061b34</b><br>EST. COST: <b class="a">~18 CU</b> · REMAINING BALANCE: <b class="g">1,416 CU</b>';
    return;
  }
  const stg = liveLiving && liveLiving.staging_status;
  if (stg && (stg.gold_episodes != null || stg.parquet_mb != null || stg.file)) {
    const parts = [];
    if (stg.file) parts.push('FILE: <b>' + esc(stg.file) + '</b>');
    if (stg.gold_episodes != null) parts.push(esc(String(stg.gold_episodes)) + ' episodes');
    if (stg.parquet_mb != null) parts.push(esc(String(stg.parquet_mb)) + ' MiB');
    let html = parts.join(' · ') || 'Staging bundle ready';
    if (stg.sha256) html += '<br>SHA-256: <b class="g">' + esc(String(stg.sha256)) + '</b>';
    el.innerHTML = html;
  } else {
    el.textContent = 'No staging bundle ready';
  }
}
function openBundleModal() { updateBundleModalMeta(); document.getElementById('bundle-modal').classList.add('show'); }
function closeBundleModal() { document.getElementById('bundle-modal').classList.remove('show'); }
function toggleMtpHeal() {
  mtpHealedPreview = !mtpHealedPreview;
  document.getElementById('mtp-heal-line').innerHTML = mtpHealedPreview
    ? 'MTP Δp = <span class="r">-1.7 pp</span> → <span class="b">1.5 MiB HEALED (+1.4 pp)</span>'
    : 'MTP Δp = <span class="a">-0.4 pp</span> → <span class="g">SKIPPED (&lt;1 pp)</span>';
  document.getElementById('mtp-preview-btn').textContent = mtpHealedPreview ? 'SHOW SKIPPED' : 'HEAL PREVIEW';
}

function setMode(m) {
  monMode = m === 'chat' ? 'chat' : 'monitor';
  document.getElementById('btn-mon').classList.toggle('active', monMode === 'monitor');
)MS_UI_12";
        s += R"MS_UI_13(  document.getElementById('btn-chat').classList.toggle('active', monMode === 'chat');
  document.getElementById('composer').classList.toggle('show', monMode === 'chat');
  renderMultiBatchStrips();
  renderSessionViews();
}
function setM2Mode(m) {
  m2Mode = m === 'chat' ? 'chat' : 'monitor';
  document.getElementById('m2-btn-mon').classList.toggle('active', m2Mode === 'monitor');
  document.getElementById('m2-btn-chat').classList.toggle('active', m2Mode === 'chat');
  document.getElementById('m2-composer').classList.toggle('show', m2Mode === 'chat');
  renderMultiBatchStrips();
  renderSessionViews();
}

// ---------- Unified /api/ui-snapshot + Capped SSE Transport ----------
function mergeLiveSession(nextLs) {
  if (!nextLs || typeof nextLs !== 'object') return;
  if (!liveSession || lastSeqCursor === 0) {
    liveSession = nextLs;
  } else {
    const prevTurns = Array.isArray(liveSession.turns) ? liveSession.turns : [];
    const newTurns = Array.isArray(nextLs.turns) ? nextLs.turns : [];
    const bySeq = new Map();
    prevTurns.forEach(t => bySeq.set(t.seq, t));
    newTurns.forEach(t => bySeq.set(t.seq, t));
    const mergedTurns = Array.from(bySeq.values()).sort((a, b) => b.seq - a.seq).slice(0, 16);

    const prevTr = Array.isArray(liveSession.router_trace) ? liveSession.router_trace : [];
    const newTr = Array.isArray(nextLs.router_trace) ? nextLs.router_trace : [];
    const trSeen = new Set();
    const mergedTr = [];
    for (const r of newTr.concat(prevTr)) {
      if (trSeen.has(r.seq)) continue;
      trSeen.add(r.seq);
      mergedTr.push(r);
      if (mergedTr.length >= 48) break;
    }
    liveSession = Object.assign({}, nextLs, { turns: mergedTurns, router_trace: mergedTr });
  }
  if (typeof nextLs.latest_seq === 'number') lastSeqCursor = Math.max(lastSeqCursor, nextLs.latest_seq);
  if (typeof nextLs.latest_trace_seq === 'number') lastTraceCursor = Math.max(lastTraceCursor, nextLs.latest_trace_seq);
}

function applyUiSnapshot(snap) {
  if (!snap || typeof snap !== 'object') return;
  if (snap.health) liveHealth = snap.health;
  if (snap.stats) {
    liveStats = snap.stats;
    const act = liveStats.active || {};
    const spd = Number(act.live_decode_tps || 0);
    if (spd > 0) {
      if (spd > peakTps) peakTps = spd;
      sparkHist.push(spd);
      if (sparkHist.length > 32) sparkHist.shift();
    } else if (Array.isArray(liveStats.recent) && liveStats.recent.length > 0 && sparkHist.length === 0) {
      const rec = liveStats.recent.slice(0, 32).reverse();
      rec.forEach(r => {
        const d = Number(r.decode_tps || 0);
        if (d > 0) { sparkHist.push(d); if (d > peakTps) peakTps = d; }
      });
    }
  }
  if (snap.clm_stats) liveClm = snap.clm_stats;
  if (snap.live_session) mergeLiveSession(snap.live_session);
  if (snap.config) liveConfig = snap.config;
  const s0 = snap.slot0 || (snap.stats && snap.stats.slot0) || null;
  if (s0 && typeof s0 === 'object' && !slot0Busy) {
    liveSlot0.loaded = !!s0.loaded;
    liveSlot0.name = s0.name || '';
    liveSlot0.alpha = Number(s0.alpha || 0);
    liveSlot0.vram_mib = Number(s0.vram_mib || 0);
    if (liveSlot0.alpha > 0.001) liveSlot0.savedAlpha = liveSlot0.alpha;
  }
  const sUrl = (liveConfig && liveConfig.boot && liveConfig.boot.studio_url) ||
               (liveHealth && liveHealth.studio_url) || '';
  if (sUrl && sUrl !== liveStudioUrl) {
    liveStudioUrl = sUrl;
    const slink = document.getElementById('top-studio-link');
    if (slink) slink.href = liveStudioUrl;
  }
  if (snap.ledger) liveLedger = snap.ledger;
  if (snap.gpu_telemetry) liveGpu = snap.gpu_telemetry;
  if (snap.living_core_summary) {
    liveLiving = snap.living_core_summary;
    const tl = liveLiving && liveLiving.training_live_status;
    if (tl && !userPickedTarget && !demoMode) {
      if (tl.backend === 'colab_g4' || tl.backend === 'ssh_remote') {
        t3Target = 'g4';
        remoteProvider = tl.backend === 'ssh_remote' ? 'ssh' : 'g4';
        g4State = tl.status === 'idle' ? 'idle' : (tl.status === 'stopped' ? 'stopped' : 'training');
      } else {
        t3Target = 'local';
        g4State = 'stopped';
      }
    }
  }
  if (typeof snap.active_turn_seq === 'number') {
    activeTurnSeq = snap.active_turn_seq;
  } else if (snap.stats && typeof snap.stats.active_turn_seq === 'number') {
    activeTurnSeq = snap.stats.active_turn_seq;
  } else if (liveSession && liveSession.current && liveSession.current.active) {
    activeTurnSeq = Number(liveSession.current.seq || 0);
  } else {
    activeTurnSeq = 0;
  }

  const setChip = (id, ledId, ok, txt) => {
    const c = document.getElementById(id), l = document.getElementById(ledId);
    if (!c || !l) return;
    c.className = 'chip-dark ' + (ok ? 'ok' : 'err');
    l.className = 'led ' + (ok ? 'g' : 'r');
    c.lastChild.textContent = txt;
  };
  setChip('set-health-chip', 'set-health-led', !!liveHealth, liveHealth ? '/health 200 OK' : '/health ERR');
  setChip('set-stats-chip', 'set-stats-led', !!liveStats, liveStats ? '/api/stats 200 OK' : '/api/stats ERR');
  setChip('set-lc-chip', 'set-lc-led', !!liveLiving, liveLiving ? '/v1/living-core OK' : '/v1/living-core —');
  renderAll();
}

function disconnectSse() {
  sseConnected = false;
  if (sseEs) { try { sseEs.close(); } catch (_) {} sseEs = null; }
  if (sseAbort) { try { sseAbort.abort(); } catch (_) {} sseAbort = null; }
}

function scheduleSseRetry() {
  if (sseRetryTimer) clearTimeout(sseRetryTimer);
  if (document.hidden || demoMode) return;
  sseRetryTimer = setTimeout(() => { if (!sseConnected && !document.hidden) connectSseStream(); }, 8000);
}

function connectSseStream() {
  disconnectSse();
  if (document.hidden || demoMode) return;
  const qs = `?since_seq=${lastSeqCursor}&since_trace=${lastTraceCursor}`;
  const url = '/api/live-session/stream' + qs;
  if (uiCfg.apiKey) {
    const ctrl = new AbortController();
    sseAbort = ctrl;
    fetch(url, { headers: authHeaders(), signal: ctrl.signal, cache: 'no-store' }).then(async resp => {
      if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);
      sseConnected = true;
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) >= 0) {
          const blk = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          const dataLine = blk.split('\n').find(l => l.startsWith('data: '));
          if (dataLine) {
            try { applyUiSnapshot(JSON.parse(dataLine.slice(6))); } catch (_) {}
          }
        }
      }
      throw new Error('SSE closed');
    }).catch(() => {
      if (sseAbort === ctrl) sseAbort = null;
      if (ctrl.signal.aborted) return;
      sseConnected = false;
      scheduleSseRetry();
      schedulePoll(900);
    });
    return;
  }
  if (typeof EventSource === 'undefined') { schedulePoll(900); return; }
  const es = new EventSource(url);
  sseEs = es;
  es.addEventListener('snapshot', ev => {
    sseConnected = true;
    try { applyUiSnapshot(JSON.parse(ev.data)); } catch (_) {}
  });
  es.onerror = () => {
    if (sseEs === es) { try { es.close(); } catch (_) {} sseEs = null; }
    sseConnected = false;
    scheduleSseRetry();
    schedulePoll(900);
  };
}

async function fetchJson(url) {
  const r = await fetch(url, { headers: authHeaders(), cache: 'no-store' });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}

async function pollOnce() {
  if (document.hidden) { schedulePoll(1500); return; }
  lastPollMs = Date.now();
  try {
    const snap = await fetchJson(`/api/ui-snapshot?since_seq=${lastSeqCursor}&since_trace=${lastTraceCursor}`);
    applyUiSnapshot(snap);
    if (!sseConnected && !demoMode) connectSseStream();
    const isBusy = !!(liveStats && liveStats.busy) || !!(liveSession && liveSession.active) || chatStreaming;
    if (!sseConnected) schedulePoll(isBusy ? 450 : 1200);
    return;
  } catch (_) {
    // Graceful fallback for legacy mock servers that only expose individual endpoints.
    const [hRes, sRes, cRes, lsRes, lcRes, s0Res] = await Promise.allSettled([
      fetchJson('/health'),
      fetchJson('/api/stats'),
      fetchJson('/v1/clm/stats'),
      fetchJson('/api/live-session'),
      fetchJson('/v1/living-core/status'),
      fetchJson('/api/slot0')
    ]);
    applyUiSnapshot({
      health: hRes.status === 'fulfilled' ? hRes.value : null,
      stats: sRes.status === 'fulfilled' ? sRes.value : null,
      clm_stats: cRes.status === 'fulfilled' ? cRes.value : null,
      live_session: lsRes.status === 'fulfilled' ? lsRes.value : null,
      living_core_summary: lcRes.status === 'fulfilled' ? lcRes.value : null,
      slot0: (s0Res.status === 'fulfilled' && s0Res.value && s0Res.value.slot0) ? s0Res.value.slot0 : null
    });
    const isBusy = !!(liveStats && liveStats.busy) || !!(liveSession && liveSession.active) || chatStreaming;
    schedulePoll(isBusy ? 500 : 1400);
  }
}

function schedulePoll(ms) {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(pollOnce, ms);
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && Date.now() - lastPollMs > 800) pollOnce();
});

// ---------- Live CRT Intervention (Abort / Force Close-Think) ----------
async function sendActiveCtl(action) {
  const seq = demoMode ? 42 : activeTurnSeq;
  if (!seq) {
    toast('No active turn to control', 3000);
    return;
  }
  if (demoMode) {
    const msg = action === 'abort' ? 'DEMO: Sent ABORT for turn #42' : 'DEMO: Sent FORCE </THINK> for turn #42';
    toast(msg, 5000);
    return;
  }
  try {
    const resp = await fetch('/api/active/' + action, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ turn_seq: seq })
    });
    const j = await resp.json().catch(() => ({}));
    if (resp.status === 409) {
      toast('Turn already finished (HTTP 409)', 5000);
    } else if (!resp.ok) {
      toast(`Control failed (HTTP ${resp.status}): ${j.error || 'error'}`, 5000);
    } else {
      toast(action === 'abort' ? `✂ Abort sent for turn #${seq}` : `⚡ Force </THINK> sent for turn #${seq}`, 5000);
    }
  } catch (e) {
    toast('Control error: ' + e.message, 5000);
  }
}

function renderActiveCtlAndXray() {
  const hasActive = demoMode ? true : (activeTurnSeq > 0);
  ['btn-abort-1','btn-closethink-1','btn-abort-2','btn-closethink-2'].forEach(id => {
    const b = document.getElementById(id);
    if (b) b.disabled = !hasActive;
  });
  const xr = demoMode
    ? { is_bust: false, cause: 'none', banner: '' }
    : (liveSession && liveSession.prefix_xray);
  const showBanner = !!(xr && xr.is_bust && xr.banner);
  ['xray-banner-1','xray-banner-2'].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    if (showBanner) {
      const isAlert = liveSession && liveSession.circuit_breakers &&
        liveSession.circuit_breakers.prefix_bust && liveSession.circuit_breakers.prefix_bust.status === 'alert';
      el.className = 'xray-banner show' + (isAlert ? '' : ' warn');
      const tokPos = xr.bust_pos !== undefined ? Number(xr.bust_pos).toLocaleString('en-US') : '';
      const cause = String(xr.cause || 'client edit').replace(/_/g, ' ');
      const bef = String(xr.before || '');
      const aft = String(xr.after || '');
      const hasDiff = !!(bef || aft);
      const sumTxt = tokPos ? `BUST @ tok ${tokPos} · ${cause}${hasDiff ? ` · −${bef.length}/+${aft.length} ch` : ''}` : String(xr.banner || '').slice(0, 120);
      const key = sumTxt + '|' + bef.slice(0, 40) + '|' + aft.slice(0, 40);
      if (el.dataset.xrayKey !== key) {
        el.dataset.xrayKey = key;
        const diffId = id + '-diff';
        el.innerHTML =
          `<div class="xray-head"><span class="xray-sum" title="${esc(xr.banner)}">${esc(sumTxt)}</span>` +
          (hasDiff ? `<button type="button" class="xray-diff-btn" onclick="const d=document.getElementById('${diffId}');if(d){d.hidden=!d.hidden;this.textContent=d.hidden?'DIFF ▸':'DIFF ▾';}">DIFF ▸</button>` : '') +
          `</div>` +
          (hasDiff ? `<div class="xray-diff-box" id="${diffId}" hidden><div class="xray-diff-before">− ${esc(bef.slice(0, 260))}</div><div class="xray-diff-after">+ ${esc(aft.slice(0, 260))}</div></div>` : '');
      }
      el.title = xr.banner;
    } else {
      el.className = 'xray-banner';
      el.dataset.xrayKey = '';
      el.innerHTML = '';
    }
  });
}

function ledBar10(pct) {
  const n = Math.round(Math.max(0, Math.min(100, Number(pct) || 0)) / 10);
  return Array.from({length: 10}, (_, i) =>
    `<i class="${i < n ? (i >= 8 ? 'r' : (i >= 6 ? 'a' : 'g')) : ''}"></i>`).join('');
}
)MS_UI_13";
        s += R"MS_UI_13B(
function renderGpuTelemetry() {
  const g = demoMode
    ? { available:true, source:'adl_bridge', gpu_name:'RX 7900 XTX', gpu_util_pct:92, mem_util_pct:64, sclk_mhz:2480, mclk_mhz:1250, power_w:318, temp_edge_c:61, temp_hotspot_c:78, temp_vram_c:74, fan_rpm:1840, fan_pct:54, duty_busy_pct:92 }
    : (liveGpu || { available:false, source:'duty_est', duty_busy_pct:(liveStats && liveStats.busy ? 100 : 0) });
  const util = g.available ? Number(g.gpu_util_pct || 0) : Number(g.duty_busy_pct || 0);
  const led1 = document.getElementById('gpu-led-1');
  const src1 = document.getElementById('gpu-src-1');
  const main1 = document.getElementById('gpu-main-1');
  const sub1 = document.getElementById('gpu-sub-1');
  const isHot = g.available && (Math.max(Number(g.temp_edge_c||0), Number(g.temp_hotspot_c||0)) >= 80 || Number(g.power_w||0) >= 350);
  if (led1) setHtml(led1, ledBar10(util));
  if (src1) {
    const rawSrc = String(g.source || 'hw');
    src1.textContent = g.available ? (rawSrc === 'adl_bridge' ? 'ADL' : rawSrc.replace('_bridge','').toUpperCase().slice(0,6)) : 'DUTY';
    src1.className = 'tag-pill' + (g.available ? '' : ' off');
  }
  if (main1) {
    main1.textContent = g.available
      ? `${Math.round(util)}% · ${Math.round(g.power_w||0)} W`
      : `DUTY ${Math.round(util)}%`;
    main1.className = 'tm-v gpu-main' + (g.available ? (isHot ? ' hot' : '') : ' off');
  }
  if (sub1) {
    const subTxt = g.available
      ? `${g.sclk_mhz||0} MHz · ${Math.round(g.temp_edge_c||0)}/${Math.round(g.temp_hotspot_c||0)}°C · Fan ${Math.round(g.fan_pct||0)}%`
      : 'No HW sensor (auto-started via start_megaslot.ps1)';
    sub1.textContent = subTxt;
    sub1.title = subTxt;
  }
  const srcEl = document.getElementById('m2-gpu-src');
  if (srcEl) {
    srcEl.textContent = g.available ? String(g.source || 'sensor').toUpperCase() : 'DUTY EST';
    srcEl.className = g.available ? 'g' : 'muted';
  }
  const led2 = document.getElementById('gpu-led-2');
  if (led2) setHtml(led2, ledBar10(util));
  const uEl = document.getElementById('m2-gpu-util');
  if (uEl) uEl.textContent = Math.round(util) + '%';
  const clkEl = document.getElementById('m2-gpu-clk');
  if (clkEl) clkEl.textContent = g.available ? `${g.sclk_mhz||0} / ${g.mclk_mhz||0} MHz` : '— / — MHz';
  const pwrEl = document.getElementById('m2-gpu-pwr');
)MS_UI_13B";
        s += R"MS_UI_14(  if (pwrEl) pwrEl.textContent = g.available ? `${Number(g.power_w||0).toFixed(0)} W` : '— W';
  const fanEl = document.getElementById('m2-gpu-fan');
  if (fanEl) fanEl.textContent = g.available ? `${Math.round(g.fan_pct||0)}% (${g.fan_rpm||0})` : '— %';
  const tmpEl = document.getElementById('m2-gpu-temp');
  if (tmpEl) tmpEl.textContent = g.available ? `${Math.round(g.temp_edge_c||0)} / ${Math.round(g.temp_hotspot_c||0)} °C` : '— / — °C';
  const vtEl = document.getElementById('m2-gpu-vramt');
  if (vtEl) vtEl.textContent = g.available && g.temp_vram_c > 0 ? `${Math.round(g.temp_vram_c)} °C` : '— °C';
}

function renderLedgerStrips() {
  const lg = demoMode
    ? { date:'demo', clients:[
        { client:'pi', turns:42, hit_pct:93.4, s_prefix:412.5, s_spec:186.2 },
        { client:'claude-code', turns:18, hit_pct:95.1, s_prefix:204.8, s_spec:91.4 }
      ]}
    : liveLedger;
  const rows = (lg && Array.isArray(lg.clients)) ? lg.clients : [];
  const html = rows.length > 0
    ? `<b class="lk">TODAY'S SAVINGS</b>` + rows.slice(0, 4).map(r =>
        `<span class="ledger-pill"><b>${esc(r.client)}</b> ${r.turns}t · ${Number(r.hit_pct||0).toFixed(1)}% hit · pre -${Number(r.s_prefix||0).toFixed(1)}s · dec -${Number(r.s_spec||0).toFixed(1)}s</span>`).join('')
    : `<b class="lk">TODAY'S SAVINGS</b><span>No completed turns yet today</span>`;
  ['ledger-strip-1','ledger-strip-2'].forEach(id => {
    const el = document.getElementById(id);
    if (el && el.innerHTML !== html) el.innerHTML = html;
  });
}

// ---------- Renderers ----------
function renderCircuitBreakers() {
  const cbs = demoMode
    ? { prefix_bust:{status:'ok',detail:'Demo OK'}, ctx_rot:{status:'ok',detail:'Demo OK'}, mtp_collapse:{status:'ok',detail:'Demo OK'}, loop_warn:{status:'ok',detail:'Demo OK'} }
    : ((liveSession && liveSession.circuit_breakers) || { prefix_bust:{status:'ok',detail:'OK'}, ctx_rot:{status:'ok',detail:'OK'}, mtp_collapse:{status:'ok',detail:'OK'}, loop_warn:{status:'ok',detail:'OK'} });
  const map = { PREFIX_BUST: cbs.prefix_bust, CTX_ROT: cbs.ctx_rot, MTP_COLLAPSE: cbs.mtp_collapse, LOOP_WARN: cbs.loop_warn };
  document.querySelectorAll('.cb-pill').forEach(btn => {
    const key = btn.dataset.cb;
    const stObj = map[key] || { status:'ok', detail:'OK' };
    const st = stObj.status || 'ok';
    btn.className = 'cb-pill' + (st === 'alert' ? ' trip' : (st === 'warn' ? ' warn' : ''));
    const ledCls = st === 'alert' ? 'r' : (st === 'warn' ? 'a' : 'g');
    const crackIco = (key === 'PREFIX_BUST' && (st === 'alert' || st === 'warn'))
      ? '<svg class="px cb-crack-svg" width="11" height="9" viewBox="0 0 13 11" aria-hidden="true"><rect x="0" y="1" width="13" height="10" fill="#2b3340"/><rect x="1" y="2" width="11" height="8" fill="#b8b5ab"/><rect x="2" y="3" width="9" height="4" fill="#2e5ea8"/><path d="M7 1h1v2h-1v1h-1v2h1v1h-1v3h-1v-3h1v-1h-1v-2h1v-1h1z" fill="#ef5350"/></svg>'
      : '';
    setHtml(btn, `${crackIco}<span class="led ${ledCls}"></span>${key} ${st.toUpperCase()}`);
    btn.title = key + ': ' + (stObj.detail || st);
  });
}

function renderSlotsAndShelves() {
  const loras = (liveStats && Array.isArray(liveStats.runtime_loras)) ? liveStats.runtime_loras : [];
  const activeLora = (liveStats && liveStats.active_lora) || '';
  const shelfItems = demoMode
    ? DEMO_SHELF
    : loras.filter(n => n !== activeLora).map((n, i) => ({
        id: n, name: n, mb: 0, hits: 0, state: 'STANDBY',
        color: ['#2b8a56','#c63737','#d99a26','#6b4fa0'][i % 4], icon: 'code'
      }));
  const pinnedName = (!demoMode && liveConfig && liveConfig.config && liveConfig.config.pinned_lora) ? liveConfig.config.pinned_lora : '';
  if (!demoMode) slot2Pinned = !!pinnedName;
  const slot1Name = demoMode ? 'Pure Thinking' : (activeLora || 'Base Core');
  const slot1Sub = demoMode ? 'Typ S · ~18 MiB BF16 · v4' : (activeLora ? ('active_lora · ' + ((liveStats && liveStats.active_lora_phase) || 'all')) : 'no runtime LoRA');
  const slot2Target = pinnedName || (shelfItems[0] ? shelfItems[0].name : '');
  const slot2Name = demoMode ? 'Software + Agentic' : (slot2Target || 'Empty / Auto');
  const slot2Sub = demoMode ? 'Typ S/S+ · 9.2 MiB @ 3b · 0µs' : (pinnedName ? 'pinned runtime LoRA' : (shelfItems[0] ? 'standby runtime LoRA' : 'no extra LoRAs'));
  const s0Wired = demoMode || liveSlot0.loaded;
  const s0Alpha = demoMode ? opsdcState.alpha : liveSlot0.alpha;
  const s0On = s0Wired && (demoMode ? (opsdcState.enabled && opsdcState.alpha > 0.001) : (liveSlot0.alpha > 0.001));
  const s0Sub = demoMode ? '12.4M BF16 · Concise low' : `${liveSlot0.name || 'opsdc'} · ${liveSlot0.vram_mib.toFixed(1)}M`;
  const slot0Html = s0Wired
    ? `<div class="slot0-bar ${s0On ? '' : 'off'}" id="slot0-opsdc-bar" onclick="toggleOpsdcSlot0()" title="Slot 0 OPSDC (Reversible α₀ ∈ [0.00, 1.15]) — click to toggle via /api/slot0">
      <span style="display:flex;align-items:center;gap:5px;font-weight:700">
        <span class="led ${s0On ? 'b' : ''}"></span>
        <span>SLOT 0 · GENERAL + REASONING</span>
        <span style="font-size:7px;opacity:0.82;font-weight:400">${esc(s0Sub)}</span>
      </span>
      <span class="slot0-chip">${s0On ? ('ON · α₀=' + s0Alpha.toFixed(2)) : 'OFF · α₀=0.00'}</span>
    </div>`
    : `<div class="slot0-bar off readonly" id="slot0-opsdc-bar" title="Slot 0: General + Reasoning (Base-only until Phase 3)">
      <span style="display:flex;align-items:center;gap:5px;font-weight:700">
        <span class="led"></span>
        <span>SLOT 0 · GENERAL + REASONING</span>
        <span style="font-size:7px;opacity:0.75;font-weight:400">Base-only (no --lora-slot0)</span>
      </span>
      <span class="slot0-chip">BASE-ONLY</span>
    </div>`;

  setHtml(document.getElementById('console-slots'), `
    ${slot0Html}
    <div class="slots-grid">
      <div class="cart-slot">
        <div class="slot-head"><span>SLOT 1 · CLARITY + STYLE</span><span style="display:flex;align-items:center;gap:3px;color:#39d353"><span class="led g"></span>${activeLora || demoMode ? 'ACTIVE' : 'BASE'}</span></div>
        <div class="plugged-cart">
          ${cartRibs()}
          <div class="plugged-sticker" style="background:#2e5ea8">
            ${iconSvg('wave','rgba(0,0,0,.22)',24)}
            <div>
              <div class="plugged-title">${demoMode ? DELTA_SVG + '<sub>t</sub>&nbsp;' : ''}${esc(slot1Name)}</div>
              <div class="plugged-sub">${esc(slot1Sub)}</div>
            </div>
          </div>
          <div class="cart-bar"><span>${activeLora ? 'LORA MOUNTED' : 'CORE DEFAULT'}</span><span style="color:#2b8a56">LOCKED</span></div>
        </div>
        ${goldPins()}
      </div>
      <div class="cart-slot">
        <div class="slot-head"><span>SLOT 2 · SOFTWARE + CODE</span><span style="display:flex;align-items:center;gap:3px;color:#f2b43b"><span class="led ${shelfItems[0]||demoMode?'a':''}"></span>${slot2Pinned?'PINNED':'0µs AUTO'}</span></div>
        <div class="plugged-cart">
          ${cartRibs()}
          <div class="plugged-sticker" style="background:${demoMode||shelfItems[0]?'#2b8a56':'#3c434d'}">
            ${iconSvg('code','rgba(0,0,0,.22)',24)}
            <div>
              <div class="plugged-title">${esc(slot2Name)}</div>
              <div class="plugged-sub">${esc(slot2Sub)}</div>
            </div>
          </div>
          <div class="cart-bar"><span>128M POOL</span><button class="pin-toggle ${slot2Pinned?'on':''}" onclick="togglePin()">${slot2Pinned?'PINNED':'PIN'}</button></div>
        </div>
        ${goldPins()}
      </div>
    </div>`);

  setHtml(document.getElementById('m2-slots'), `
    <div class="slot-pill">
      <div class="sp-hd"><span>SLOT 1 [S]</span><span style="color:#1e7342">● ${activeLora || demoMode ? 'ACTIVE' : 'BASE'}</span></div>
      <div class="sp-label" style="background:#2e5ea8">${esc(slot1Name)}</div>
      <div class="sp-foot"><span>${esc(slot1Sub)}</span><span style="color:#1e7342">LOCKED</span></div>
    </div>
    <div class="slot-pill">
      <div class="sp-hd"><span>SLOT 2 [S/S+]</span><span style="color:#9a6209">● ${slot2Pinned?'PINNED':'0µs SWAP'}</span></div>
      <div class="sp-label" style="background:${demoMode||shelfItems[0]?'#2b8a56':'#3c434d'}">${esc(slot2Name)}</div>
      <div class="sp-foot"><span>${esc(slot2Sub)}</span><button class="pin-toggle ${slot2Pinned?'on':''}" style="padding:1px 4px;font-size:6.5px" onclick="togglePin()">${slot2Pinned?'PINNED':'PIN'}</button></div>
    </div>`);

  setHtml(document.getElementById('shelf-list'), (shelfItems.length > 0
    ? shelfItems.map(c => `
      <div class="shelf-cart">
        <div style="border:2px solid #222;background:${c.color};padding:2px;display:grid;place-items:center">${iconSvg(c.icon,c.color,20)}</div>
        <div style="min-width:0"><div class="sc-title">${esc(c.name)}</div><div class="sc-sub">${esc(c.tier || (c.mb ? c.mb+' MiB · Slot 2' : 'Slot 2'))}</div></div>
        <div class="sc-col"><span class="state-chip ${c.state==='AUTO'?'auto':''}"><span class="led ${c.state==='AUTO'?'b':''}"></span>${c.state}</span>${c.hits?`<span class="hit-ct">${c.hits} hits</span>`:''}</div>
      </div>`).join('')
    : '<div style="padding:8px;font-size:8px;color:#d8be96;text-align:center">No standby runtime LoRAs loaded</div>'
  ) + '<div class="wood-ledge"><div class="ledge-bracket"></div><div class="ledge-bracket"></div></div>');

  setHtml(document.getElementById('m2-rail-carts'), shelfItems.length > 0
    ? shelfItems.map(c => `<div class="sr-cart"><div class="sr-bar" style="background:${c.color}"></div><div style="min-width:0"><div class="sr-name">${esc(c.name)}</div><div class="sr-meta"><span>${esc(c.tier ? c.tier.split('·')[0].trim() : (c.mb?c.mb+'M':'LoRA'))}</span><span class="sr-tag">${c.state}</span></div></div></div>`).join('')
    : '<div style="font-size:7.5px;color:#d8be96;padding:4px">No standby LoRAs</div>');

  // MemCards from liveLiving.memcard_status or demo
  const mcData = demoMode
    ? [{name:'dev-docs', status:'HIT 4.2ms', seated:true, bay:'MEM-1'}, {name:'ui-tokens', status:'HIT 3.8ms', seated:true, bay:'MEM-2'}, {name:'wiki-50k', status:'READY', seated:false, bay:'NVMe'}]
    : ((liveLiving && liveLiving.memcard_status && Array.isArray(liveLiving.memcard_status.cards))
        ? liveLiving.memcard_status.cards.map((c,i) => ({name:c.name||('card-'+i), status:c.status||'READY', seated:i<2, bay:c.tier||'DDR5'}))
        : []);
  setHtml(document.getElementById('console-mems'), mcData.length > 0
    ? mcData.slice(0,2).map((m,i) => `<div class="mem-slot"><div class="mem-sub"><span>MEM-${i+1}</span><span class="led g"></span></div><div class="mem-plugged"><span>${esc(m.name)}</span><span style="font-size:7px;color:#2b8a56">${esc(m.status)}</span></div></div>`).join('')
    : '<div class="mem-slot"><div class="mem-sub"><span>MEM-1</span><span class="led"></span></div><div class="mem-plugged"><span>None</span><span style="font-size:7px;color:#555">IDLE</span></div></div><div class="mem-slot"><div class="mem-sub"><span>MEM-2</span><span class="led"></span></div><div class="mem-plugged"><span>None</span><span style="font-size:7px;color:#555">IDLE</span></div></div>');
  setHtml(document.getElementById('mem-shelf-list'), mcData.length > 0
    ? mcData.map(m => `<div class="mem-card-chip ${m.seated?'active':''}"><svg class="px" width="16" height="19" viewBox="0 0 8 10"><rect x="0" y="0" width="8" height="10" fill="#3a3d45"/><rect x="1" y="1" width="6" height="5" fill="${m.seated?'#2b8a56':'#7a7d85'}"/><rect x="2" y="7" width="1" height="2" fill="#e0b341"/><rect x="4" y="7" width="1" height="2" fill="#e0b341"/><rect x="6" y="7" width="1" height="2" fill="#e0b341"/></svg><div><div class="t">${esc(m.name)}</div><div class="s">0 MiB · ${esc(m.bay)}</div></div><span class="mem-hit ${m.seated?'on':''}">${esc(m.status)}</span></div>`).join('')
    : '<div style="padding:6px;font-size:7.8px;color:#d8be96;text-align:center">No memory cards</div>');
  const m2RailMems = document.getElementById('m2-rail-mems');
  if (m2RailMems) {
    setHtml(m2RailMems, mcData.length > 0
      ? mcData.slice(0,2).map(m => `<div class="sr-mem"><span style="font-weight:700">${esc(m.name)}</span><span style="font-size:7.5px;font-weight:700;color:${m.seated?'#2b8a56':'#3d4047'}">${esc(m.status)}</span></div>`).join('')
      : '<div class="sr-mem"><span style="color:#666">No memory cards</span><span>—</span></div>');
  }
  const m2MemMini = document.getElementById('m2-mem-mini');
  if (m2MemMini) {
    setHtml(m2MemMini, (mcData.length > 0
      ? mcData.slice(0,2).map((m,i) => `<div class="mm-row"><span>MEM-${i+1} · ${esc(m.name)}</span><b>${esc(m.status)}</b></div>`).join('')
      : '<div class="mm-row"><span>MEM-1</span><b>—</b></div><div class="mm-row"><span>MEM-2</span><b>—</b></div>')
      + '<div style="display:flex;justify-content:space-between;font-size:7px;color:#8f9ea8;padding:0 2px"><span>MEMCARD V2.5 CPU</span><span>0M</span></div>');
  }
  const lcMemCards = document.getElementById('lc-mem-cards');
  if (lcMemCards) {
    if (demoMode) {
      setHtml(lcMemCards, '<div class="mc-tile"><div class="n"><span>dev_docs</span><span class="led g"></span></div><div class="v">46</div><div class="s">BM25F+Lock · 12ms</div></div>' +
        '<div class="mc-tile"><div class="n"><span>wiki_50k</span><span class="led b"></span></div><div class="v">50K</div><div class="s">NVMe-mmap · 0M</div></div>' +
        '<div class="mc-tile"><div class="n"><span>user_rules</span><span class="led g"></span></div><div class="v">38</div><div class="s">Diff-BAN Warn</div></div>');
    } else if (mcData.length > 0) {
      setHtml(lcMemCards, mcData.slice(0,3).map(m => `<div class="mc-tile"><div class="n"><span>${esc(m.name)}</span><span class="led ${m.seated?'g':'b'}"></span></div><div class="v">${esc(m.status)}</div><div class="s">${esc(m.bay)}</div></div>`).join(''));
    } else {
      setHtml(lcMemCards, '<div style="grid-column:1/-1;font-size:7.5px;color:#8fa19b;padding:4px;text-align:center">No memory cards</div>');
    }
  }

  // CLM Turbo Lager
)MS_UI_14";
        s += R"MS_UI_14B(  const clmHits = liveClm ? Number(liveClm.clm_draft_hits || 0) : 0;
  const clmAcc = liveClm ? Number(liveClm.clm_draft_accepts || 0) : 0;
  const clmPct = clmHits > 0 ? ((clmAcc / clmHits) * 100).toFixed(0) + '%' : '—';
  const clmList = demoMode
    ? DEMO_CLMS
    : (liveClm && liveClm.enabled
        ? [{ id:'live-t1', name:(liveClm.clm_path||'tier1.clm').split(/[\\/]/).pop(), hit:clmPct, sub:'T1: '+fmtTok(liveClm.tier1_entries||0)+' · T2: '+fmtTok(liveClm.tier2_entries||0), active:true }]
        : []);
  setHtml(document.getElementById('turbo-lager-list'), clmList.length > 0
    ? clmList.map(ch => `<div class="clm-item ${ch.active||demoMode?'active':''}"><svg class="px" width="22" height="18" viewBox="0 0 12 10"><rect x="1" y="1" width="10" height="8" fill="#181b20"/><rect x="2" y="2" width="8" height="4" fill="#2b8a56"/><rect x="3" y="3" width="6" height="1" fill="#f2c14e"/><rect x="2" y="7" width="2" height="1" fill="#e0b341"/><rect x="5" y="7" width="2" height="1" fill="#e0b341"/><rect x="8" y="7" width="2" height="1" fill="#e0b341"/></svg><div><div class="clm-name">${esc(ch.name)}</div><div class="clm-sub">${esc(ch.sub || 'AUTO-MATCH')}</div></div><div class="clm-rate">HIT ${esc(ch.hit)}</div></div>`).join('')
    : '<div style="padding:6px;font-size:7.8px;color:#b7c2be;text-align:center">CLM sidecar disabled</div>');
  setHtml(document.getElementById('m2-rail-clms'), clmList.length > 0
    ? clmList.map(ch => `<div class="sr-clm active"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(ch.name)}</span><b>${esc(ch.hit)}</b></div>`).join('')
    : '<div style="font-size:7.5px;color:#b7c2be;padding:4px">CLM off</div>');
}

function renderCoreAndTelemetry() {
  const s = liveStats;
  const h = liveHealth;
  const modelId = demoMode ? 'Swift-NemoChonk-95B-v5' : ((s && s.model_id) || (h && h.model_id) || 'connecting...');
  const backend = demoMode ? 'hip' : ((s && s.backend) || (h && h.backend) || '—');
  const kvMode = demoMode ? 'k4v2' : ((s && s.kv_cache) || '—');
  const drafter = demoMode ? 'mtp+ngram' : ((s && s.drafter) || '—');
  const vramUsedGib = demoMode ? 20.97 : (s && s.vram ? (s.vram.used_mib / 1024) : 0);
  const vramTotGib = demoMode ? 23.30 : (s && s.vram ? (s.vram.total_mib / 1024) : 0);
  const vramRatio = vramTotGib > 0 ? (vramUsedGib / vramTotGib) : 0;
)MS_UI_14B";
        s += R"MS_UI_15(  const seqLen = demoMode ? 43600 : (s && s.context ? Number(s.context.seq_len || 0) : 0);
  const maxCtx = demoMode ? 1048576 : (s && s.context ? Number(s.context.max_context || 0) : 0);
  const ctxPct = maxCtx > 0 ? ((seqLen / maxCtx) * 100) : 0;

  const act = (s && s.active) || {};
  const busy = demoMode ? true : (!!(s && s.busy) || !!(liveSession && liveSession.active));
  const curTurn = (liveSession && liveSession.current) || null;
  const isPrefill = !demoMode && ((curTurn && curTurn.active && curTurn.phase === 'prefill') || act.phase === 'prefill');
  const livePreTps = isPrefill ? Number((curTurn && curTurn.active && curTurn.phase === 'prefill' ? curTurn.live_prefill_tps : act.live_prefill_tps) || 0) : 0;
  const prePct = isPrefill ? Number((curTurn && curTurn.active && curTurn.phase === 'prefill' ? curTurn.prefill_pct : act.prefill_pct) || 0) : 0;
  const preEtaS = isPrefill ? Number((curTurn && curTurn.active && curTurn.phase === 'prefill' ? curTurn.prefill_eta_s : act.prefill_eta_s) || 0) : 0;
  const preElapS = isPrefill ? Number((curTurn && curTurn.active && curTurn.phase === 'prefill' ? curTurn.prefill_elapsed_s : act.prefill_elapsed_s) || 0) : 0;
  const tps = demoMode ? 296.8 : (isPrefill ? 0 : Number((curTurn && curTurn.live_decode_tps) || act.live_decode_tps || (sparkHist.length ? sparkHist[sparkHist.length-1] : 0)));
  const peak = demoMode ? 407.5 : Math.max(peakTps, tps);

  // Topbar
  document.getElementById('top-core-led').className = 'led ' + (s || h || demoMode ? 'g' : 'r');
  document.getElementById('top-core-txt').textContent = 'CORE: ' + (modelId.length > 22 ? modelId.slice(0,22) : modelId);
  document.getElementById('top-vram-pill').textContent = vramTotGib > 0 ? `${vramUsedGib.toFixed(2)}/${vramTotGib.toFixed(2)} GiB` : '— / — GiB';
  // TURBO BAY is the only live decode tok/s readout on the CONSOLE tab.
  const genLbl = curTab === 'console' ? 'GENERATING' : `GENERATING ${tps.toFixed(1)} t/s`;
  const genPill = document.getElementById('top-gen-pill');
  const genLed = document.getElementById('top-gen-led');
  const genTxt = document.getElementById('top-gen-txt');
  genPill.className = 'sys-pill ' + (busy ? 'live' : '');
  genLed.className = 'led ' + (isPrefill ? 'a' : (busy ? 'g' : ''));
  genTxt.textContent = isPrefill
    ? (prePct > 0 ? `PREFILLING ${prePct.toFixed(0)}%` : 'PREFILLING')
    : (busy ? genLbl : 'IDLE');

  // Core bay
  document.getElementById('core-model-name').textContent = modelId;
  document.getElementById('core-model-sub').textContent = `${backend.toUpperCase()} · KV ${kvMode} · ${maxCtx ? fmtTok(maxCtx) : '—'} ctx`;
  document.getElementById('core-model-detail').textContent = s ? `Uptime ${fmtUptime(s.uptime_s)} · ${s.totals ? s.totals.requests : 0} reqs` : (demoMode ? '19.81 GiB Core · 100% VRAM' : 'Waiting for /api/stats');
  document.getElementById('core-residency-lbl').textContent = demoMode ? '100% VRAM' : (s ? backend.toUpperCase() : '—');
  document.getElementById('core-vram-txt').textContent = vramTotGib > 0 ? `${vramUsedGib.toFixed(2)} / ${vramTotGib.toFixed(2)} GiB` : '— / — GiB';
  const moeVramLbl = (s && s.moe_cache && s.moe_cache.vram_mib != null)
    ? (Number(s.moe_cache.vram_mib) >= 1024 ? `MoE ${(Number(s.moe_cache.vram_mib) / 1024).toFixed(1)}G` : `MoE ${Math.round(Number(s.moe_cache.vram_mib))}M`)
    : 'VRAM Live';
  document.getElementById('core-vram-left').textContent = demoMode ? 'Core 19.81 + Cart 0.03' : moeVramLbl;
  document.getElementById('core-vram-right').textContent = maxCtx ? `Ctx ${fmtTok(seqLen)}/${fmtTok(maxCtx)}` : '—';
  const vFill = Math.round(Math.min(1, vramRatio) * 20);
  setHtml(document.getElementById('vram-seg'), Array.from({length:20}, (_,i) => `<div class="seg ${i < vFill ? (i >= 18 ? 'on-r' : (i >= 15 ? 'on-a' : 'on-g')) : ''}"></div>`).join(''));
  setHtml(document.getElementById('m2-vram-seg'), Array.from({length:20}, (_,i) => `<div class="ms ${i < vFill ? (i >= 17 ? 'g' : 'c') : ''}"></div>`).join(''));

  // Turbo Bay
  document.getElementById('turbo-title-txt').textContent = demoMode ? 'FastMTP-v6 + 1.5M LoRA' : ('Drafter: ' + drafter);
  document.getElementById('mounted-clm').textContent = demoMode ? 'CHIP: megaslot-cpp.clm' : (liveClm && liveClm.enabled ? 'CHIP: ' + (liveClm.clm_path||'tier1.clm').split(/[\\/]/).pop() : 'CHIP: OFF');
  document.getElementById('speed-num').textContent = isPrefill ? '—' : tps.toFixed(1);
  document.getElementById('speed-unit').textContent = isPrefill ? `PREFILLING · PEAK ${peak.toFixed(1)}` : `tok/s · PEAK ${peak.toFixed(1)}`;
  const specPct = demoMode ? 77.3 : (curTurn && curTurn.spec_verified ? Math.min(100, curTurn.spec_accept_pct) : (s && s.totals && s.totals.spec_verified > 0 ? Math.min(100, (s.totals.spec_accepted / s.totals.spec_verified) * 100) : 0));
  document.getElementById('acc-txt').textContent = specPct > 0 ? `ACCEPT ${specPct.toFixed(1)}%` : 'ACCEPT —';
  document.getElementById('turbo-breakdown').textContent = demoMode ? 'MTP 66% · .clm 91%' : (s && s.totals ? `Steps ${s.totals.spec_steps} · Out ${fmtTok(s.totals.output_tokens)}` : 'MTP — · .clm —');
  const sFill = isPrefill ? 0 : Math.round(Math.min(1, tps / Math.max(peak, 250)) * 22);
  setHtml(document.getElementById('speed-seg'), Array.from({length:22}, (_,i) => `<div class="seg ${i < sFill ? (i >= 17 ? 'on-r' : (i >= 12 ? 'on-a' : 'on-g')) : ''}"></div>`).join(''));

  // Telemetry Bar
  const promptTok = demoMode ? 42600 : Number((curTurn && curTurn.prompt_tokens) || act.prompt_tokens || 0);
  const prefixHit = demoMode ? 38400 : Number((curTurn && curTurn.prefix_hit) || act.prefix_hit || 0);
  const hitPct = promptTok > 0 ? ((prefixHit / promptTok) * 100).toFixed(1) : '0.0';
  const preTps = demoMode ? 2840 : (isPrefill ? livePreTps : Number((curTurn && curTurn.prefill_tps) || 0));
  const ttftMs = demoMode ? 1480 : Number(act.prefill_ms || 0);
  const thinkTok = demoMode ? 642 : Number((curTurn && curTurn.reasoning_tokens) || act.reasoning_tokens || 0);
  const ansTok = demoMode ? 318 : Number((curTurn && curTurn.answer_tokens) || Math.max(0, Number(act.output_tokens||0) - thinkTok));

  if (isPrefill) {
    document.getElementById('tm-prefill-state').textContent = `PREFILLING ${prePct.toFixed(0)}%`;
    document.getElementById('tm-prefill-main').innerHTML = `<span class="b">${livePreTps > 0 ? Math.round(livePreTps).toLocaleString() : '—'} tok/s</span> · ${prePct.toFixed(1)}% · ETA ${preEtaS > 0 ? preEtaS.toFixed(1)+'s' : '—'}`;
    document.getElementById('tm-prefill-sub').textContent = `Elapsed ${preElapS.toFixed(1)}s · Prompt ${fmtTok(promptTok)} · Hit ${fmtTok(prefixHit)} (${hitPct}%)`;
  } else {
    document.getElementById('tm-prefill-state').textContent = (s && s.prefix_ring && s.prefix_ring.enabled) || demoMode ? 'PREFIX: WARM' : 'PREFIX: OFF';
    document.getElementById('tm-prefill-main').innerHTML = `<span class="b">${preTps > 0 ? Math.round(preTps).toLocaleString() : '—'} tok/s</span> · TTFT ${ttftMs > 0 ? (ttftMs/1000).toFixed(2)+' s' : '—'}`;
    document.getElementById('tm-prefill-sub').textContent = `Prompt ${fmtTok(promptTok)} · Prefix Hit ${fmtTok(prefixHit)} (${hitPct}%)`;
  }
  document.getElementById('tm-ctx-pct').textContent = ctxPct.toFixed(1) + '% CTX';
  document.getElementById('tm-tok-main').innerHTML = `Think <span class="a">${thinkTok}t</span> · Ans <span class="g">${ansTok}t</span>`;
  document.getElementById('tm-tok-sub').textContent = `Context: ${fmtTok(seqLen)} / ${maxCtx ? fmtTok(maxCtx) : '—'}`;
  document.getElementById('tm-dec-state').className = isPrefill ? 'a' : (busy ? 'g' : 'muted');
  document.getElementById('tm-dec-state').textContent = isPrefill ? '● PREFILLING' : (busy ? '● GENERATING' : '● IDLE');
  const specSteps = demoMode ? 338 : Number((s && s.totals && s.totals.spec_steps) || 0);
  const meanK = demoMode ? 2.84 : (specSteps > 0 ? Number(s.totals.spec_verified || 0) / specSteps : 0);
  document.getElementById('tele-spec-sub').textContent = `Drafter ${drafter} · Mean k ${meanK > 0 ? meanK.toFixed(2) : '—'} · Steps ${fmtTok(specSteps)}`;
  document.getElementById('tele-acc').textContent = specPct > 0 ? `Accept ${specPct.toFixed(1)}%` : 'Accept —';
  document.getElementById('tm-vram-main').textContent = vramTotGib > 0 ? `${vramUsedGib.toFixed(2)} / ${vramTotGib.toFixed(2)} GiB` : '— / — GiB';
  document.getElementById('tm-vram-sub').textContent = s && s.prefix_ring ? `Prefix Ring ${s.prefix_ring.kv_live}/${s.prefix_ring.kv_slots} slots` : (demoMode ? '19.81 Core + 0.03 Carts + 1.13 KV' : 'Waiting for /api/stats');

  // Tab 2 mini-deck & right rail
  document.getElementById('m2-core-name').textContent = modelId;
  document.getElementById('m2-core-sub').textContent = `${backend.toUpperCase()} · ${vramTotGib > 0 ? vramUsedGib.toFixed(2)+' / '+vramTotGib.toFixed(2)+' GiB' : '—'}`;
  document.getElementById('m2-drafter-name').textContent = drafter;
  document.getElementById('m2-top-clm').textContent = demoMode ? 'megaslot-cpp.clm' : (liveClm && liveClm.enabled ? 'CLM ON' : 'CLM OFF');
  document.getElementById('m2-top-spd').textContent = isPrefill ? '—' : tps.toFixed(1);
  document.getElementById('m2-top-unit').textContent = isPrefill ? `PREFILLING · PEAK ${peak.toFixed(1)}` : `tok/s · PEAK ${peak.toFixed(1)}`;
  document.getElementById('m2-top-acc').textContent = specPct > 0 ? `ACCEPT ${specPct.toFixed(1)}%` : 'ACCEPT —';
  document.getElementById('m2-rail-state').className = isPrefill ? 'a' : (busy ? 'g' : 'muted');
  document.getElementById('m2-rail-state').textContent = isPrefill ? '● PREFILLING' : (busy ? '● GENERATING' : '● IDLE');
  document.getElementById('rail-spd').innerHTML = isPrefill
    ? `— <span style="font-size:9.5px;color:#f2c14e">prefilling</span>`
    : `${tps.toFixed(1)} <span style="font-size:9.5px;color:#93a39d">tok/s</span>`;
  document.getElementById('m2-rail-peak').textContent = peak.toFixed(1);
  document.getElementById('rail-acc').textContent = specPct > 0 ? specPct.toFixed(1)+'%' : '—';
  const tcEl = document.getElementById('rail-turbo-chip');
  if (tcEl) tcEl.textContent = demoMode ? 'FastMTP-v6 + 1.5M' : drafter;
  document.getElementById('rail-clm').textContent = demoMode ? 'megaslot-cpp.clm' : (liveClm && liveClm.enabled ? 'ACTIVE' : 'OFF');
  document.getElementById('m2-pre-tps').textContent = preTps > 0 ? Math.round(preTps).toLocaleString()+' tok/s' : '—';
  document.getElementById('m2-ttft').textContent = isPrefill
    ? (preEtaS > 0 ? `${prePct.toFixed(0)}% · ETA ${preEtaS.toFixed(1)}s` : `${prePct.toFixed(0)}%`)
    : (ttftMs > 0 ? (ttftMs/1000).toFixed(2)+' s' : '—');
  document.getElementById('m2-prompt-tok').textContent = fmtTok(promptTok);
  document.getElementById('m2-prefix-hit').textContent = `${fmtTok(prefixHit)} (${hitPct}%)`;
  document.getElementById('m2-ctx-pct').textContent = ctxPct.toFixed(1) + '%';
  document.getElementById('m2-think-tok').textContent = thinkTok + 't';
  document.getElementById('m2-ans-tok').textContent = ansTok + 't';
  document.getElementById('m2-ctx-txt').textContent = `${fmtTok(seqLen)} / ${maxCtx ? fmtTok(maxCtx) : '—'}`;
  document.getElementById('m2-ctx-bar-pre').style.width = Math.min(100, maxCtx > 0 ? (promptTok / maxCtx * 100) : 0).toFixed(2) + '%';
  document.getElementById('m2-ctx-bar-th').style.width = Math.min(100, maxCtx > 0 ? (thinkTok / maxCtx * 100) : 0).toFixed(2) + '%';
  document.getElementById('m2-ctx-bar-an').style.width = Math.min(100, maxCtx > 0 ? (ansTok / maxCtx * 100) : 0).toFixed(2) + '%';
  document.getElementById('m2-vram-txt').textContent = vramTotGib > 0 ? `${vramUsedGib.toFixed(2)} / ${vramTotGib.toFixed(2)} GiB` : '— / — GiB';
  const m2vc = document.getElementById('m2-v-core');
  const m2vca = document.getElementById('m2-v-cart');
  const m2vk = document.getElementById('m2-v-kv');
  const m2vbr = document.getElementById('m2-vram-breakdown');
  if (demoMode) {
    if (m2vc) m2vc.style.width = '85%';
    if (m2vca) m2vca.style.width = '0.8%';
    if (m2vk) m2vk.style.width = '4.8%';
    if (m2vbr) m2vbr.innerHTML = '<span>19.81 Core</span><span>0.03 Carts</span><span>1.13 KV</span>';
  } else {
    if (m2vc) m2vc.style.width = (vramTotGib > 0 ? Math.min(100, vramRatio * 100).toFixed(1) : '0') + '%';
    if (m2vca) m2vca.style.width = '0%';
    if (m2vk) m2vk.style.width = '0%';
    const mv = (s && s.moe_cache && s.moe_cache.vram_mib != null) ? (Number(s.moe_cache.vram_mib) / 1024).toFixed(2) + ' GiB MoE' : '';
    if (m2vbr) m2vbr.innerHTML = mv ? `<span>${esc(mv)}</span>` : '';
  }

  const spBars = demoMode ? DEMO_SPARK : sparkHist;
)MS_UI_15";
        s += R"MS_UI_15B(  const spMax = Math.max(100, ...spBars);
  if (spBars.length > 0) {
    const padded = spBars.length >= 32 ? spBars.slice(-32) : Array(32 - spBars.length).fill(0).concat(spBars);
    setHtml(document.getElementById('sparkline'), padded.map(v => {
      if (v <= 0) return '<div class="s-bar" style="height:4%;background:#1e242c"></div>';
      const h = Math.max(12, Math.round((v / spMax) * 100));
      const cls = v >= spMax * 0.92 ? 'pk' : (v >= spMax * 0.7 ? 'hi' : '');
      return `<div class="s-bar ${cls}" style="height:${h}%"></div>`;
    }).join(''));
  } else {
    setHtml(document.getElementById('sparkline'), '<div style="margin:auto;font-size:7.5px;color:#7e8f89">No decode samples yet</div>');
  }

  // Router trace
  const traces = demoMode
    ? [{ts_str:'10:01:44',tag:'SLOT 1',detail:'Δ_t Pure Thinking',metric:'18M',status:'ok'},
       {ts_str:'10:01:45',tag:'CLM',detail:'megaslot-cpp.clm',metric:'84%',status:'ok'},
       {ts_str:'10:01:46',tag:'PREFIX',detail:'38.4K/42.6K hit',metric:'90.1%',status:'ok'},
       {ts_str:'10:01:47',tag:'DONE',detail:'pi 960t (stop)',metric:'296.8 t/s',status:'ok'}]
    : ((liveSession && Array.isArray(liveSession.router_trace)) ? liveSession.router_trace.slice(0, 10) : []);
  setHtml(document.getElementById('route-log'), traces.length > 0
    ? traces.map(r => `<div class="rl-row ${r.status==='warn'||r.status==='alert'?'a':(r.status==='info'?'b':'')}"><span class="rl-ts">${esc(r.ts_str||'')}</span><span>${esc(r.tag)} · ${esc(r.detail)}</span><span class="rl-tag">${esc(r.metric||'')}</span></div>`).join('')
    : '<div style="font-size:8px;color:#7e8f89;padding:6px">No activity yet</div>');
  document.getElementById('m2-trace-seq').textContent = liveSession ? ('SEQ #' + (liveSession.latest_seq || 0)) : 'LIVE';
  // Context Scalability (p50 Medians & Context Buckets, PR #100)
  const scaleSrc = demoMode
    ? {
        medians: { reqs: 5, decode_tps_p50: 150.0, prefill_tps_256plus_p50: 1000.0 },
        context_buckets: [
          { bucket: '0-4K', reqs: 3, hit_pct: 73.3, decode_tps_p50: 150.0, decode_tps_p10: 110.0, decode_tps_p90: 190.0, prefill_tps_p50: 1000.0, prefill_tps_256plus_p50: 1000.0, prefill_ms_p50: 500.0 },
          { bucket: '64K-128K', reqs: 2, hit_pct: 65.2, decode_tps_p50: 150.0, decode_tps_p10: 126.0, decode_tps_p90: 174.0, prefill_tps_p50: 900.0, prefill_tps_256plus_p50: 900.0, prefill_ms_p50: 32200.0 }
        ]
      }
    : (s || (liveSession && liveSession.stats) || null);
  const scaleMed = (scaleSrc && scaleSrc.medians) ? scaleSrc.medians : null;
  const scaleBkts = (scaleSrc && Array.isArray(scaleSrc.context_buckets)) ? scaleSrc.context_buckets : [];
  const scSum = document.getElementById('m2-scale-summary');
  if (scSum) {
    scSum.textContent = (scaleMed && Number(scaleMed.reqs) > 0)
      ? `p50 dec ${Number(scaleMed.decode_tps_p50 || 0).toFixed(1)} · pre ${Number(scaleMed.prefill_tps_256plus_p50 || scaleMed.prefill_tps_p50 || 0).toFixed(0)} t/s`
      : '—';
  }
  const scBody = document.getElementById('m2-scale-body');
  if (scBody) {
    setHtml(scBody, scaleBkts.length > 0
      ? scaleBkts.map(b => {
          const p50 = Number(b.decode_tps_p50 || 0).toFixed(1);
          const p10 = Number(b.decode_tps_p10 || 0).toFixed(0);
          const p90 = Number(b.decode_tps_p90 || 0).toFixed(0);
          const pre = Number(b.prefill_tps_256plus_p50 || b.prefill_tps_p50 || 0);
          const preTxt = pre > 0 ? pre.toFixed(0) : '—';
          const pms = Number(b.prefill_ms_p50 || 0);
          const pmsTxt = pms >= 1000 ? (pms / 1000).toFixed(1) + 's' : (pms > 0 ? pms.toFixed(0) + 'ms' : '—');
          return `<tr><td>${esc(b.bucket || '')}</td><td>${Number(b.reqs || 0)}</td><td>${Number(b.hit_pct || 0).toFixed(1)}%</td><td><b>${p50}</b> <span class="rng">(${p10}–${p90})</span></td><td>${preTxt}</td><td>${pmsTxt}</td></tr>`;
        }).join('')
      : '<tr><td colspan="6" style="text-align:center;color:#7e8f89">No context buckets yet</td></tr>');
  }
  const m2t = document.getElementById('m2-toast');
  if (m2t) {
    m2t.textContent = demoMode
      ? 'DEMO PREVIEW · Watching pi session #42'
      : (curTurn ? `Watching ${curTurn.client || 'session'} #${curTurn.seq || 0}` : 'Waiting for a session');
  }

  if (liveHealth || liveStats) {
    toast((demoMode ? 'DEMO PREVIEW · ' : 'LIVE · ') + `${modelId} · ${backend.toUpperCase()} · ${busy ? genLbl : 'IDLE'} · /health OK`);
  }
}

function blkToggleHtml(bkey, text, extraCls, detKey) {
  const lines = countTextLines(text);
  const exp = isBlockExpanded(bkey);
  const forceShow = (lines > 3 || String(text || '').length > 260) ? 1 : 0;
  const lbl = exp ? '[- 3L]' : (lines > 3 ? `[+ EXPAND · ${lines}L]` : '[+ EXPAND]');
  const disp = (exp || forceShow) ? 'inline-flex' : 'none';
  return `<button type="button" class="blk-toggle-btn ${extraCls||''} ${exp?'expanded':''}" data-bkey="${esc(bkey)}" ${detKey?`data-tkey="${esc(detKey)}"`:''} data-force-show="${forceShow}" style="display:${disp}">${esc(lbl)}</button>`;
}

// Compact (CONSOLE tab) variants omit decode tok/s: TURBO BAY already shows it.
function turnTokTotal(turn) { return (Number(turn.reasoning_tokens)||0) + (Number(turn.answer_tokens)||0); }
function turnBadgeText(turn, compact) {
  const pre = turn.active && turn.phase === 'prefill';
  const preTps = Math.round(Number(turn.live_prefill_tps) || 0);
  const pct = (Number(turn.prefill_pct) || 0).toFixed(0);
  const phase = (turn.phase||'idle').toUpperCase();
  if (!compact) return pre ? `PREFILL · ${preTps} tok/s (${pct}%)` : `${phase} · ${(Number(turn.live_decode_tps)||0).toFixed(1)} tok/s`;
  const eta = Number(turn.prefill_eta_s) || 0;
  if (pre) return `PREFILL · ${preTps} tok/s · ${pct}%${eta > 0 ? ` · ETA ${eta.toFixed(1)}s` : ''}`;
  return `${turn.active ? 'DECODING' : phase} · ${turnTokTotal(turn)}t`;
}
function turnFootText(turn, compact) {
  if (turn.active && turn.phase === 'prefill') return `Prefill ${Math.round(Number(turn.live_prefill_tps) || 0)} tok/s`;
  return compact ? `Out ${turnTokTotal(turn)}t` : `${(Number(turn.live_decode_tps)||0).toFixed(1)} tok/s`;
}

function renderTurnHtml(turn, compact, scope) {
)MS_UI_15B";
        s += R"MS_UI_16(  if (!turn) return '';
  const inc = Array.isArray(turn.incoming_tools) ? turn.incoming_tools : [];
  const tcs = Array.isArray(turn.tool_calls) ? turn.tool_calls : [];
  const privacyOff = liveSession && liveSession.capture_text === false;
  const tKey = `${scope}:${turn.seq}`;
  const prKey = `${turn.seq}:prompt`;
  const thKey = `${turn.seq}:think`;
  const anKey = `${turn.seq}:ans`;
  const isOpen = isThinkOpen(tKey, turn.active && turn.phase === 'thinking');
  const prLines = countTextLines(turn.prompt_preview);
  const thLines = countTextLines(turn.reasoning);
  const anLines = countTextLines(turn.content);
  const toolsHtml = inc.length > 0
    ? `<div class="${compact?'tools-strip':'tool-stack'}">${inc.map(t => `<div class="${compact?'tool-pill':'tool-item'}"><span><span class="ok">✓</span> <b>${esc(t.name)}</b> ×${t.count}</span> <span class="dim">${compact ? '· ' : ''}${fmtTok(t.chars)} ch</span></div>`).join('')}</div>`
    : '';
  const callsHtml = tcs.length > 0
    ? `<div class="${compact?'tools-strip':'tool-stack'}">${tcs.map(tc => `<div class="${compact?'tool-pill':'tool-item'}"><span><span class="a">→</span> <b>${esc(tc.name)}</b>&nbsp;</span><span class="dim">${esc((tc.args_preview||'').slice(0,80))}</span></div>`).join('')}</div>`
    : '';
  const thinkBlock = turn.reasoning
    ? `<details class="think-box" data-tkey="${esc(tKey)}" ${isOpen?'open':''}><summary><span class="think-sum-lbl">[THINK] · ${turn.reasoning_tokens||0}t</span><span class="think-sum-right">${blkToggleHtml(thKey, turn.reasoning, 'think', tKey)}<span>▾ TOGGLE</span></span></summary><div class="think-content"><div class="blk-tail ${isBlockExpanded(thKey)?'blk-expanded':''}" data-bkey="${esc(thKey)}" data-lines="${thLines}">${esc(turn.reasoning)}</div></div></details>`
    : (privacyOff && turn.reasoning_tokens > 0 ? `<div class="msg-head"><span class="a">[THINK] ${turn.reasoning_tokens}t (text stripped: LIVE_MONITOR=0)</span></div>` : '');
  const bodyContent = turn.content
    ? `<div class="ans-content blk-tail ${isBlockExpanded(anKey)?'blk-expanded':''}" data-bkey="${esc(anKey)}" data-lines="${anLines}" style="margin-top:4px;white-space:pre-wrap;word-break:break-word">${esc(turn.content)}${turn.active?'<span class="stream-cursor"></span>':''}</div>`
    : (turn.active ? `<div class="ans-content ans-placeholder blk-tail" data-bkey="${esc(anKey)}" data-lines="1" style="margin-top:4px;white-space:pre-wrap;word-break:break-word">Streaming<span class="stream-cursor"></span></div>` : (privacyOff ? `<div class="ans-content ans-placeholder blk-tail" data-bkey="${esc(anKey)}" data-lines="1" style="white-space:pre-wrap;word-break:break-word">(output text hidden by MEGASLOT_UI_LIVE_MONITOR=0)</div>` : `<div class="ans-content blk-tail" data-bkey="${esc(anKey)}" data-lines="0" style="white-space:pre-wrap;word-break:break-word"></div>`));
  const badgeTxt = turnBadgeText(turn, compact);
  const footSpdTxt = turnFootText(turn, compact);
  return `
    <div class="session-meta">
      <span><strong>CLIENT:</strong> ${esc(turn.client)} · <strong>ENDPOINT:</strong> ${esc(turn.endpoint)} · <strong>LORA:</strong> <span class="a">${esc(turn.active_lora||'base')}</span></span>
      <span class="live-badge"><span class="led ${turn.active?(turn.phase==='prefill'?'a':'g'):'b'}"></span>${esc(badgeTxt)}</span>
    </div>
    ${turn.prompt_preview ? `<div class="msg-block"><div class="msg-head"><span style="color:#8ab4f8">${esc(turn.client)} · TASK PROMPT</span><span>#${turn.seq} · ${fmtTok(turn.prompt_tokens)} tok</span><span class="msg-head-right">${blkToggleHtml(prKey, turn.prompt_preview, '', '')}</span></div><div class="msg-body pi-user"><div class="blk-tail ${isBlockExpanded(prKey)?'blk-expanded':''}" data-bkey="${esc(prKey)}" data-lines="${prLines}">${esc(turn.prompt_preview)}</div></div></div>` : ''}
    ${toolsHtml}
    <div class="msg-block">
      <div class="msg-head"><span class="g">${esc(turn.model||'MEGASLOT')}</span><span class="turn-hit-meta">Hit ${Number(turn.prefix_hit_ratio||0).toFixed(1)}%</span><span class="turn-fin-meta">${esc(turn.finish_reason||'')}</span><span class="msg-head-right">${turn.content?blkToggleHtml(anKey, turn.content, '', ''):''}</span></div>
      <div class="msg-body">${thinkBlock}${bodyContent}</div>
      ${callsHtml}
      <div class="msg-footer"><strong class="turn-spd-meta">${esc(footSpdTxt)}</strong><span>·</span><span class="turn-tok-meta">Think ${turn.reasoning_tokens||0}t · Answer ${turn.answer_tokens||0}t</span><span>·</span><span class="turn-spec-meta">Spec ${Math.min(100, Number(turn.spec_accept_pct)||0).toFixed(1)}%</span></div>
    </div>`;
}

function patchTurnDom(el, turn, compact, scope) {
  if (!el || !turn) return;
  const incLen = Array.isArray(turn.incoming_tools) ? turn.incoming_tools.length : 0;
  const tcLen = Array.isArray(turn.tool_calls) ? turn.tool_calls.length : 0;
  const hasPrompt = !!turn.prompt_preview;
  const hasThink = !!turn.reasoning;
  const hasContent = !!turn.content;
  const key = `${scope}:${turn.seq}:${incLen}:${tcLen}:${hasPrompt?1:0}:${hasThink?1:0}:${hasContent?1:0}`;
  if (el.dataset.turnKey !== key) {
    el.innerHTML = renderTurnHtml(turn, compact, scope);
    bindThinkSummaryHandlers(el);
    bindBlockToggleHandlers(el);
    syncBlockTailState(el);
    el.dataset.turnKey = key;
    return;
  }
  // In-place update preserves <details> open state, expanded blocks, and active text selection across SSE/poll frames.
  const lb = el.querySelector('.live-badge');
  if (lb) {
    const ledCls = turn.active ? (turn.phase === 'prefill' ? 'a' : 'g') : 'b';
    const nextTxt = turnBadgeText(turn, compact);
    const ledEl = lb.querySelector('.led');
    if (ledEl && ledEl.className !== 'led ' + ledCls) ledEl.className = 'led ' + ledCls;
    if (lb.lastChild && lb.lastChild.textContent !== nextTxt) lb.lastChild.textContent = nextTxt;
  }
  const prKey = `${turn.seq}:prompt`;
  const thKey = `${turn.seq}:think`;
  const anKey = `${turn.seq}:ans`;
  el.querySelectorAll('.blk-tail[data-bkey]').forEach(tail => {
    if (tail.dataset.bkey === prKey && typeof turn.prompt_preview === 'string') {
      if (tail.textContent !== turn.prompt_preview) tail.textContent = turn.prompt_preview;
      tail.dataset.lines = String(countTextLines(turn.prompt_preview));
    }
  });
  const tSum = el.querySelector('.think-sum-lbl');
  if (tSum) {
    const nextSum = `[THINK] · ${turn.reasoning_tokens||0}t`;
    if (tSum.textContent !== nextSum) tSum.textContent = nextSum;
  }
  const tBody = el.querySelector('.think-content .blk-tail') || el.querySelector('.think-content');
  if (tBody && typeof turn.reasoning === 'string') {
    if (tBody.textContent !== turn.reasoning) tBody.textContent = turn.reasoning;
    const thL = countTextLines(turn.reasoning);
    tBody.dataset.lines = String(thL);
    const tb = el.querySelector(`.blk-toggle-btn[data-bkey="${thKey}"]`);
    if (tb) tb.dataset.forceShow = (thL > 3 || turn.reasoning.length > 260) ? '1' : '0';
  }
  const dEl = el.querySelector('details.think-box');
  if (dEl) {
    const tKey = `${scope}:${turn.seq}`;
    const wantOpen = isThinkOpen(tKey, turn.active && turn.phase === 'thinking');
    if (dEl.open !== wantOpen) {
      dEl.open = wantOpen;
    }
  }
  const aEl = el.querySelector('.ans-content');
  if (aEl) {
    if (turn.content) {
      aEl.classList.remove('ans-placeholder');
      aEl.style.color = '';
      aEl.style.whiteSpace = 'pre-wrap';
      aEl.style.wordBreak = 'break-word';
      const curCursor = !!aEl.querySelector('.stream-cursor');
      const txtOnly = aEl.firstChild ? aEl.firstChild.textContent : '';
      if (txtOnly !== turn.content || curCursor !== !!turn.active) {
        if (!aEl.firstChild || aEl.firstChild.nodeType !== 3) {
          aEl.textContent = turn.content;
        } else if (aEl.firstChild.textContent !== turn.content) {
          aEl.firstChild.textContent = turn.content;
        }
        if (turn.active && !aEl.querySelector('.stream-cursor')) {
          const sp = document.createElement('span');
          sp.className = 'stream-cursor';
          aEl.appendChild(sp);
        } else if (!turn.active) {
          const sc = aEl.querySelector('.stream-cursor');
          if (sc) sc.remove();
        }
      }
      const anL = countTextLines(turn.content);
      aEl.dataset.lines = String(anL);
      const ab = el.querySelector(`.blk-toggle-btn[data-bkey="${anKey}"]`);
      if (ab) ab.dataset.forceShow = (anL > 3 || turn.content.length > 260) ? '1' : '0';
    } else if (!turn.active) {
      const privacyOff = liveSession && liveSession.capture_text === false;
      const wantTxt = privacyOff ? '(output text hidden by MEGASLOT_UI_LIVE_MONITOR=0)' : '';
      if (aEl.textContent !== wantTxt) aEl.textContent = wantTxt;
    }
  }
  const hEl = el.querySelector('.turn-hit-meta');
  if (hEl) {
    const ht = `Hit ${Number(turn.prefix_hit_ratio||0).toFixed(1)}%`;
    if (hEl.textContent !== ht) hEl.textContent = ht;
  }
  const fEl = el.querySelector('.turn-fin-meta');
  if (fEl && fEl.textContent !== (turn.finish_reason||'')) fEl.textContent = turn.finish_reason||'';
  const sEl = el.querySelector('.turn-spd-meta');
  if (sEl) {
    const st = turnFootText(turn, compact);
    if (sEl.textContent !== st) sEl.textContent = st;
  }
  const tkEl = el.querySelector('.turn-tok-meta');
  if (tkEl) {
    const tt = `Think ${turn.reasoning_tokens||0}t · Answer ${turn.answer_tokens||0}t`;
    if (tkEl.textContent !== tt) tkEl.textContent = tt;
  }
  const spEl = el.querySelector('.turn-spec-meta');
  if (spEl) {
    const spt = `Spec ${Math.min(100, Number(turn.spec_accept_pct)||0).toFixed(1)}%`;
    if (spEl.textContent !== spt) spEl.textContent = spt;
  }
  syncBlockTailState(el);
}

function renderChatHtml(scope) {
  if (chatHistory.length === 0) {
    return `<div class="empty-crt"><h3>What are you working on?</h3></div>`;
  }
  return chatHistory.map((m, idx) => {
    if (m.role === 'user') {
      const pk = `chat-${idx}:prompt`;
      return `<div class="msg-block"><div class="msg-head"><span style="color:#8ab4f8">YOU · megaslot-chat</span><span class="msg-head-right">${blkToggleHtml(pk, m.content, '', '')}</span></div><div class="msg-body pi-user"><div class="blk-tail ${isBlockExpanded(pk)?'blk-expanded':''}" data-bkey="${esc(pk)}" data-lines="${countTextLines(m.content)}">${esc(m.content)}</div></div></div>`;
    }
    const ck = `${scope}:chat:${idx}`;
    const thKey = `chat-${idx}:think`;
    const anKey = `chat-${idx}:ans`;
    const open = isThinkOpen(ck, m.streaming && !m.content);
    const tb = m.reasoning
      ? `<details class="think-box" data-tkey="${esc(ck)}" ${open?'open':''}><summary><span>[THINK]</span><span class="think-sum-right">${blkToggleHtml(thKey, m.reasoning, 'think', ck)}<span>▾ TOGGLE</span></span></summary><div class="think-content"><div class="blk-tail ${isBlockExpanded(thKey)?'blk-expanded':''}" data-bkey="${esc(thKey)}" data-lines="${countTextLines(m.reasoning)}">${esc(m.reasoning)}</div></div></details>`
      : '';
    return `<div class="msg-block"><div class="msg-head"><span class="g">MEGASLOT</span><span>${esc(m.meta||'')}</span><span class="msg-head-right">${m.content?blkToggleHtml(anKey, m.content, '', ''):''}</span></div><div class="msg-body">${tb}<div class="ans-content blk-tail ${isBlockExpanded(anKey)?'blk-expanded':''}" data-bkey="${esc(anKey)}" data-lines="${countTextLines(m.content)}" style="margin-top:4px;white-space:pre-wrap;word-break:break-word">${esc(m.content)}${m.streaming?'<span class="stream-cursor"></span>':''}</div></div></div>`;
  }).join('');
}

function mbPhaseInfo(slot) {
  if (!slot || !slot.active) return { code: 'idle', label: 'IDLE', cls: 'idle' };
  const p = String(slot.phase || '').toLowerCase();
  if (p === 'prefill') return { code: 'prefill', label: 'PREFILL', cls: 'ph-prefill' };
  if (p === 'thinking') return { code: 'think', label: 'THINK', cls: 'ph-think' };
  if (p === 'generating') return { code: 'answer', label: 'ANSWER', cls: 'ph-answer' };
  if (p === 'tool_call') return { code: 'tool', label: 'TOOL', cls: 'ph-tool' };
  if (p === 'admitted') return { code: 'admit', label: 'ADMIT', cls: 'ph-admit' };
  return { code: 'answer', label: p ? p.toUpperCase() : 'ACTIVE', cls: 'ph-answer' };
}

function mbShortLabel(sessId, client, maxLen) {
  const s = String(sessId || '').trim() || String(client || '').trim() || 'req';
  const lim = maxLen || 14;
  return s.length > lim ? (s.slice(0, lim - 1) + '…') : s;
}

function mbShortEffort(eff) {
  const e = String(eff || '').trim().toUpperCase();
  if (!e) return '';
  if (e === 'PERSISTENT') return 'PERSIST';
  return e.slice(0, 7);
}

function getMultiBatchState() {
  const ls = (!demoMode && liveSession && typeof liveSession === 'object') ? liveSession : {};
  const slots = Array.isArray(ls.slots) ? ls.slots.filter(x => x && typeof x === 'object') : [];
  const queued = Array.isArray(ls.queued) ? ls.queued.filter(x => x && typeof x === 'object') : [];
  const cfgMax = Number(ls.max_batch_slots);
  const maxSlotIdx = slots.reduce((m, s) => Math.max(m, Number.isFinite(Number(s.slot_id)) ? Number(s.slot_id) : 0), -1);
  const maxBatchSlots = Math.max(
    1,
    Math.min(8, Number.isFinite(cfgMax) && cfgMax > 0 ? Math.round(cfgMax) : 1),
    maxSlotIdx + 1);
  const showMulti = !demoMode && (maxBatchSlots > 1 || slots.length > 1 || queued.length > 0);
  const activeCount = Number.isFinite(Number(ls.active_slot_count))
    ? Math.max(slots.length, Math.round(Number(ls.active_slot_count)))
    : slots.length;
  let aggDecTps = 0;
  let aggPreTps = 0;
  for (const s of slots) {
    if (String(s.phase || '').toLowerCase() === 'prefill') {
      const pt = Number(s.live_prefill_tps);
      if (Number.isFinite(pt) && pt > 0) aggPreTps += pt;
    } else {
      const dt = Number(s.live_decode_tps);
      if (Number.isFinite(dt) && dt > 0) aggDecTps += dt;
    }
  }
  return { slots, queued, maxBatchSlots, showMulti, activeCount, aggDecTps, aggPreTps };
}

function toggleSelectSlotSeq(seq) {
  const n = Number(seq || 0);
  if (!(n > 0)) return;
  selectedSlotSeq = (selectedSlotSeq === n) ? 0 : n;
  renderMultiBatchStrips();
  renderSessionViews();
}

function renderMultiBatchStrips() {
  const mb = getMultiBatchState();
  if (selectedSlotSeq > 0 && !mb.slots.some(s => Number(s.seq || 0) === selectedSlotSeq)) {
    selectedSlotSeq = 0;
  }
  const bySlotId = new Map();
  for (const s of mb.slots) {
    const sid = Number.isFinite(Number(s.slot_id)) ? Math.max(0, Math.round(Number(s.slot_id))) : 0;
    if (!bySlotId.has(sid)) bySlotId.set(sid, s);
  }
  const laneCount = mb.maxBatchSlots <= 1 ? Math.max(1, mb.slots.length) : mb.maxBatchSlots;
  const colsCls = laneCount === 2 ? 'cols-2' : (laneCount === 3 ? 'cols-3' : '');

  const buildHtml = (compact) => {
    const lanes = [];
    for (let i = 0; i < laneCount; ++i) {
      const sl = bySlotId.get(i) || null;
      const pi = mbPhaseInfo(sl);
      if (!sl) {
        lanes.push(
          `<div class="mb-lane idle">` +
            `<div class="mb-l-top"><span class="mb-l-id">SLOT ${i}</span><span class="mb-l-ph">IDLE</span></div>` +
            `<div class="mb-l-mid"><span class="mb-l-sess">—</span><span class="mb-l-tps">—</span></div>` +
            `<div class="mb-pbar"><div class="mb-pfill" style="width:0%"></div></div>` +
            `<div class="mb-l-bot"><span>T:0 A:0</span><span>H:— · S:—</span></div>` +
          `</div>`
        );
        continue;
      }
      const seqNum = Number(sl.seq || 0);
      const isSel = (selectedSlotSeq > 0 && selectedSlotSeq === seqNum);
      const fullLbl = String(sl.session_id || sl.client || ('req#' + (sl.req_id || seqNum)));
      const shortLbl = mbShortLabel(sl.session_id, sl.client, compact ? 12 : 18);
      const effTxt = mbShortEffort(sl.effort);
      const isPre = String(sl.phase || '').toLowerCase() === 'prefill';
      const prePctRaw = Number(sl.prefill_pct);
      const prePct = Number.isFinite(prePctRaw) ? Math.max(0, Math.min(100, prePctRaw)) : 0;
      const tpsVal = isPre ? Number(sl.live_prefill_tps || 0) : Number(sl.live_decode_tps || 0);
      const tpsTxt = (Number.isFinite(tpsVal) && tpsVal > 0)
        ? (isPre ? (Math.round(tpsVal) + ' pf/s') : (tpsVal.toFixed(1) + ' t/s'))
        : (isPre ? (prePct.toFixed(0) + '%') : '—');
      const rTok = Math.max(0, Math.round(Number(sl.reasoning_tokens || 0)));
      const aTok = Math.max(0, Math.round(Number(sl.answer_tokens || 0)));
      const pTok = Math.max(0, Math.round(Number(sl.prompt_tokens || 0)));
      const hitPct = Number(sl.prefix_hit_ratio);
      const hitTxt = Number.isFinite(hitPct) ? (hitPct.toFixed(0) + '%') : '0%';
      const specVer = Number(sl.spec_verified || 0);
      const specPct = Number(sl.spec_accept_pct);
      const specTxt = (specVer > 0 && Number.isFinite(specPct)) ? (Math.min(100, Math.max(0, specPct)).toFixed(0) + '%') : '—';
      const fillCls = isPre ? 'prefill' : 'done';
      const fillW = isPre ? prePct : (pTok > 0 || prePct > 0 ? 100 : 0);
      lanes.push(
        `<button type="button" class="mb-lane active ${pi.cls} ${isSel ? 'sel' : ''}" data-slot-seq="${seqNum}" title="${esc(fullLbl + (sl.model ? ' · ' + sl.model : '') + (sl.req_id ? ' · req #' + sl.req_id : ''))}">` +
          `<div class="mb-l-top"><span class="mb-l-id">SLOT ${i}</span><span class="mb-l-ph ${pi.code}">${esc(pi.label)}</span></div>` +
          `<div class="mb-l-mid"><span class="mb-l-sess">${esc(shortLbl)}</span>${effTxt ? `<span class="mb-l-eff">${esc(effTxt)}</span>` : ''}<span class="mb-l-tps">${esc(tpsTxt)}</span></div>` +
          `<div class="mb-pbar"><div class="mb-pfill ${fillCls}" style="width:${fillW.toFixed(1)}%"></div></div>` +
          `<div class="mb-l-bot"><span>T:${rTok} A:${aTok} · P:${esc(fmtTok(pTok))}</span><span>H:${esc(hitTxt)} · S:${esc(specTxt)}</span></div>` +
        `</button>`
      );
    }
    const qHtml = mb.queued.length > 0
      ? `<div class="mb-queue"><span class="mb-q-lbl">QUEUE: ${mb.queued.length} wartend</span>` +
        mb.queued.map((q, idx) => {
          const qPos = Number(q.queue_position) > 0 ? Math.round(Number(q.queue_position)) : (idx + 1);
          const qFull = String(q.session_id || q.client || ('req#' + (q.req_id || qPos)));
          const qLbl = mbShortLabel(q.session_id, q.client, compact ? 11 : 16);
          const qEff = mbShortEffort(q.effort);
          const qWait = Number.isFinite(Number(q.waiting_s)) ? Math.max(0, Number(q.waiting_s)).toFixed(1) : '0.0';
          const qTok = fmtTok(Math.max(0, Math.round(Number(q.prompt_tokens || 0))));
          return `<span class="mb-q-item" title="${esc(qFull + (q.req_id ? ' · req #' + q.req_id : ''))}">` +
            `<span class="pos">#${qPos}</span><span>${esc(qLbl)}</span>` +
            `${qEff ? `<span class="eff">${esc(qEff)}</span>` : ''}` +
            `<span class="dim">${esc(qTok)} · ${esc(qWait)}s</span></span>`;
        }).join('') + `</div>`
      : '';
    const aggParts = [`<span class="mb-agg">Σ ${mb.aggDecTps.toFixed(1)} tok/s</span>`];
    if (mb.aggPreTps > 0) aggParts.push(`<span class="mb-agg pf">PF ${Math.round(mb.aggPreTps)} t/s</span>`);
    aggParts.push(`<span class="mb-q-cnt ${mb.queued.length > 0 ? 'has-q' : ''}">QUEUE: ${mb.queued.length} wartend</span>`);
    return (
      `<div class="mb-bar">` +
        `<div class="mb-bar-l"><span>MULTI-BATCH B=${laneCount}</span><span>${mb.slots.length}/${laneCount} ACTIVE</span></div>` +
        `<div class="mb-bar-r">${aggParts.join('<span>·</span>')}</div>` +
      `</div>` +
      `<div class="mb-lanes ${colsCls}">${lanes.join('')}</div>` +
      qHtml
    );
  };

  [['mb-strip-1', true, monMode === 'monitor'], ['mb-strip-2', false, m2Mode === 'monitor']].forEach(([id, isCompact, isMon]) => {
    const el = document.getElementById(id);
    if (!el) return;
    if (!mb.showMulti || !isMon) {
      el.hidden = true;
      el.dataset.mbHtml = '';
      if (el.innerHTML) el.innerHTML = '';
      return;
    }
    el.hidden = false;
    const html = buildHtml(isCompact);
    if (el.dataset.mbHtml !== html) {
      el.innerHTML = html;
      el.dataset.mbHtml = html;
      el.querySelectorAll('.mb-lane.active[data-slot-seq]').forEach(btn => {
        btn.addEventListener('click', () => toggleSelectSlotSeq(btn.dataset.slotSeq));
      });
    }
  });
}

function renderSessionViews() {
  const mb = getMultiBatchState();
  const pickedSlot = (selectedSlotSeq > 0)
    ? mb.slots.find(s => Number(s.seq || 0) === selectedSlotSeq)
    : null;
  const curTurn = demoMode
    ? { seq:42, active:true, phase:'generating', client:'pi', endpoint:'/v1/messages', model:'Swift-NemoChonk-95B-v5', active_lora:'slot1-dt-v4', prompt_tokens:42600, prefix_hit:38400, prefix_hit_ratio:90.1, reasoning_tokens:642, answer_tokens:318, live_decode_tps:296.8, spec_accept_pct:77.3, prompt_preview:'Tighten evict_planner.hpp watermark logic so Slot 2 stays warm during multi-file C++ refactors.', incoming_tools:[{name:'read_file',count:1,chars:4800},{name:'grep_search',count:1,chars:920}], reasoning:'1. Slot 1 stays frozen in arena 0.\n2. Raising watermark 0.85 -> 0.92 avoids premature spills.', content:'Updated should_evict_kv() watermark guard from 0.85f to 0.92f.', tool_calls:[] }
    : (pickedSlot || (liveSession && liveSession.current));
  const multiHdr = (!demoMode && (mb.slots.length > 1 || mb.queued.length > 0))
    ? `B=${mb.maxBatchSlots} · ${mb.slots.length}/${mb.maxBatchSlots} ACTIVE · Σ ${mb.aggDecTps.toFixed(1)} tok/s · Q:${mb.queued.length}`
    : '';

  const t1 = document.getElementById('session-log');
  if (monMode === 'chat') {
    document.getElementById('crt-title-txt').textContent = 'CHAT';
    const nextChat = renderChatHtml('m1');
    if (t1.dataset.turnKey !== 'chat' || t1.dataset.chatHtml !== nextChat) {
      t1.innerHTML = nextChat;
      bindThinkSummaryHandlers(t1);
      bindBlockToggleHandlers(t1);
      syncBlockTailState(t1);
      t1.dataset.turnKey = 'chat';
      t1.dataset.chatHtml = nextChat;
    }
  } else {
    document.getElementById('crt-title-txt').textContent = multiHdr
      ? `LIVE MONITOR · ${multiHdr}`
      : (curTurn
)MS_UI_16";
        s += R"MS_UI_17(        ? `LIVE MONITOR · ${curTurn.client} · ${curTurn.endpoint} · #${curTurn.seq}`
        : 'Waiting for a session');
    if (curTurn) patchTurnDom(t1, curTurn, true, 'm1');
  }
  applyAutoScroll(t1);

  const t2 = document.getElementById('m2-pi-stream');
  if (m2Mode === 'chat') {
    document.getElementById('m2-title-txt').textContent = 'CHAT';
    const nextChat = renderChatHtml('m2');
    if (t2.dataset.turnKey !== 'chat' || t2.dataset.chatHtml !== nextChat) {
      t2.innerHTML = nextChat;
      bindThinkSummaryHandlers(t2);
      bindBlockToggleHandlers(t2);
      syncBlockTailState(t2);
      t2.dataset.turnKey = 'chat';
      t2.dataset.chatHtml = nextChat;
    }
  } else {
    document.getElementById('m2-title-txt').textContent = multiHdr
      ? `2ND-MONITOR · ${multiHdr}`
      : (curTurn
        ? `2ND-MONITOR · ${curTurn.client} · ${curTurn.endpoint} · #${curTurn.seq}`
        : 'Waiting for a session');
    if (curTurn) patchTurnDom(t2, curTurn, false, 'm2');
  }
  applyAutoScroll(t2);
}

// ---------- Built-in Streaming SSE Chat ----------
async function sendChatMessage(inputId) {
  const inp = document.getElementById(inputId);
  const txt = (inp && inp.value || '').trim();
  if (!txt || chatStreaming) return;
  inp.value = '';
  chatHistory.push({ role:'user', content:txt });
  const assistantMsg = { role:'assistant', content:'', reasoning:'', streaming:true, meta:'streaming...' };
  chatHistory.push(assistantMsg);
  chatStreaming = true;
  document.getElementById('btn-chat-send').style.display = 'none';
  document.getElementById('btn-chat-stop').style.display = '';
  document.getElementById('m2-chat-send').style.display = 'none';
  document.getElementById('m2-chat-stop').style.display = '';
  renderSessionViews();

  const effort = (document.getElementById('chat-effort') && document.getElementById('chat-effort').value) || '';
  const tbVal = parseInt((document.getElementById('chat-think-budget') && document.getElementById('chat-think-budget').value) || '-1', 10);
  const tempVal = parseFloat((document.getElementById('chat-temp') && document.getElementById('chat-temp').value) || String(uiCfg.temp || 0));
  const payload = {
    model: (liveStats && liveStats.model_id) || (liveHealth && liveHealth.model_id) || 'megaslot',
    messages: chatHistory.slice(0, -1).map(m => {
      const o = { role: m.role, content: m.content };
      if (m.role === 'assistant' && m.reasoning) o.reasoning_content = m.reasoning;
      return o;
    }),
    stream: true,
    temperature: Number.isFinite(tempVal) ? tempVal : 0.0,
    top_p: uiCfg.topP,
    min_p: uiCfg.minP
  };
  if (effort) payload.reasoning_effort = effort;
  if (Number.isFinite(tbVal) && tbVal >= 0) payload.thinking_budget = tbVal;

  chatAbort = new AbortController();
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type':'application/json', 'X-MegaSlot-Client':'megaslot-chat' }),
      body: JSON.stringify(payload),
      signal: chatAbort.signal
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const frame = buf.slice(0, idx); buf = buf.slice(idx + 2);
        for (const line of frame.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const raw = line.slice(5).trim();
          if (raw === '[DONE]') continue;
          try {
            const j = JSON.parse(raw);
            const delta = j.choices && j.choices[0] && j.choices[0].delta;
            if (delta) {
              if (delta.reasoning_content) assistantMsg.reasoning += delta.reasoning_content;
              if (delta.content) assistantMsg.content += delta.content;
              renderSessionViews();
            }
            if (j.timings && j.timings.predicted_per_second) {
              assistantMsg.meta = Number(j.timings.predicted_per_second).toFixed(1) + ' tok/s';
            }
          } catch (_) {}
        }
      }
    }
    if (assistantMsg.meta === 'streaming...') assistantMsg.meta = 'done';
  } catch (e) {
    assistantMsg.meta = e.name === 'AbortError' ? 'stopped' : ('error: ' + e.message);
  } finally {
    assistantMsg.streaming = false;
    chatStreaming = false;
    chatAbort = null;
    document.getElementById('btn-chat-send').style.display = '';
    document.getElementById('btn-chat-stop').style.display = 'none';
    document.getElementById('m2-chat-send').style.display = '';
    document.getElementById('m2-chat-stop').style.display = 'none';
    renderSessionViews();
  }
}
function stopChatStream() { if (chatAbort) chatAbort.abort(); }

// ---------- Tab 3 Living Core & Training ----------
async function queueLivingCoreAction(action, payload) {
  try {
    const resp = await fetch('/v1/living-core/' + action, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type':'application/json' }),
      body: JSON.stringify(payload || {})
    });
    const j = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      lcToast(`REJECTED (HTTP ${resp.status}): ${j.error || 'action blocked'}`, 5000);
      return;
    }
    lcToast(`QUEUED ${action} → ${j.action_id || 'pending_action.json'} (atomic file write)`, 5000);
    fxSaved('lc-toast', 'view-living');
    pollOnce();
  } catch (e) {
    lcToast(`Action ${action} failed: ${e.message}`, 5000);
  }
}

function drawDualSparkline(lossArr, klArr) {
  const svg = document.getElementById('dual-spark-svg');
  if (!svg) return;
  if (!lossArr || lossArr.length < 2) {
    svg.innerHTML = `<text x="350" y="95" fill="#7f918c" font-size="11" text-anchor="middle" font-family="Cascadia Mono,Consolas,monospace">No active training trace (training_live_status.json)</text>`;
    return;
  }
  const legL = document.getElementById('spark-leg-loss');
  const legK = document.getElementById('spark-leg-kl');
  if (legL) legL.innerHTML = `<span class="lg-dot" style="background:#39d353"></span>Loss (${lossArr[0].toFixed(2)} → ${lossArr[lossArr.length-1].toFixed(3)})`;
  if (legK && klArr && klArr.length) legK.innerHTML = `<span class="lg-dot" style="background:#f2b43b"></span>KL Anchor (${klArr[0].toFixed(3)} → ${klArr[klArr.length-1].toFixed(3)} nats)`;
  const W=700,H=185,padL=40,padR=44,padT=10,padB=22,pw=W-padL-padR,ph=H-padT-padB;
  const n = lossArr.length;
  const minL = Math.min(...lossArr)*0.9, maxL = Math.max(...lossArr)*1.05 + 0.01;
  const minK = 0, maxK = Math.max(0.016, ...(klArr||[0.016]));
  const xAt = i => padL + (i / (n - 1)) * pw;
  const yLoss = v => padT + (1 - (v - minL) / (maxL - minL)) * ph;
  const yKl = v => padT + (1 - (v - minK) / (maxK - minK)) * ph;
  const lossPts = lossArr.map((v,i) => `${xAt(i).toFixed(1)},${yLoss(v).toFixed(1)}`).join(' ');
  const klPts = (klArr||lossArr.map(()=>0)).map((v,i) => `${xAt(i).toFixed(1)},${yKl(v).toFixed(1)}`).join(' ');
  let grid = '';
  [0,0.25,0.5,0.75,1].forEach(t => {
    const y = (padT + t * ph).toFixed(1);
    grid += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#222a35" stroke-width="1"/>`;
    grid += `<text x="${padL-6}" y="${(+y)+3.5}" fill="#6ee085" font-size="10.5" text-anchor="end" font-family="Cascadia Mono,Consolas,monospace">${(maxL-t*(maxL-minL)).toFixed(2)}</text>`;
    grid += `<text x="${W-padR+6}" y="${(+y)+3.5}" fill="#f2c14e" font-size="10.5" text-anchor="start" font-family="Cascadia Mono,Consolas,monospace">${(maxK-t*(maxK-minK)).toFixed(3)}</text>`;
  });
  const areaPts = `${padL},${(padT+ph).toFixed(1)} ${lossPts} ${xAt(n-1).toFixed(1)},${(padT+ph).toFixed(1)}`;
  svg.innerHTML = `${grid}<polygon points="${areaPts}" fill="rgba(57,211,83,0.12)"/><polyline points="${lossPts}" fill="none" stroke="#39d353" stroke-width="2.6"/><polyline points="${klPts}" fill="none" stroke="#f2b43b" stroke-width="2.3" stroke-dasharray="6,3.5"/>`;
}

function renderTab3() {
)MS_UI_17";
        s += R"MS_UI_17B(  const localOnly = (t3Target === 'local');
  const readonly = !!(liveLiving && liveLiving.readonly);
  const tl = demoMode ? null : (liveLiving && liveLiving.training_live_status);
  const stg = demoMode ? null : (liveLiving && liveLiving.staging_status);
  const can = demoMode ? null : (liveLiving && liveLiving.canary_report);
  const eng = (liveLiving && liveLiving.engine) || {};

  document.getElementById('hw-bar').classList.toggle('local-only', localOnly);
  document.getElementById('remote-card-full').style.display = localOnly ? 'none' : '';
  document.getElementById('remote-card-pill').style.display = localOnly ? '' : 'none';
  document.getElementById('sovereign-pill').style.display = localOnly ? 'inline-flex' : 'none';
  document.getElementById('loc-card-title').textContent = localOnly
    ? 'STANDALONE LOCAL RIG (RX 7900 XTX · 7950X3D · 24 GB)'
    : 'LOCAL RIG (RX 7900 XTX · 7950X3D · 0 CU)';
  document.getElementById('prev-btn-g4').className = (!localOnly && g4State !== 'stopped') ? 'active g4' : '';
  document.getElementById('prev-btn-loc').className = localOnly ? 'active loc' : '';

  const isSsh = (remoteProvider === 'ssh');
  document.getElementById('prov-g4').className = !isSsh ? 'active' : '';
  document.getElementById('prov-ssh').className = isSsh ? 'active ssh' : '';
  document.getElementById('remote-card-title').textContent = isSsh ? 'REMOTE SSH GPU (96 GB LINUX HOST)' : 'COLAB G4 (96 GB BLACKWELL)';
  document.getElementById('tgt-btn-local').className = localOnly ? 'active local' : '';
  document.getElementById('tgt-btn-g4').className = !localOnly ? 'active g4' : '';
  document.getElementById('tgt-hint').textContent = localOnly ? '100% SOVEREIGN · ZERO CLOUD' : '';
  const g4GpuEl = document.getElementById('g4-gpu-val');
  if (g4GpuEl) g4GpuEl.textContent = demoMode ? '96%' : '—';
  const g4TmpEl = document.getElementById('g4-temp-val');
  if (g4TmpEl) g4TmpEl.textContent = demoMode ? '68°C · 340 W' : '—';
  const g4VrEl = document.getElementById('g4-vram-val');
  if (g4VrEl) g4VrEl.textContent = demoMode ? '78.4 / 96.0 GiB' : '—';
  const g4CuEl = document.getElementById('g4-cu-bal');
  if (g4CuEl) g4CuEl.textContent = demoMode ? '1,416.0 CU' : '—';
  const g4BnEl = document.getElementById('g4-burn-val');
  if (g4BnEl) g4BnEl.textContent = demoMode ? 'Burn: 11.6 CU/h' : '—';
  const g4JcEl = document.getElementById('g4-job-cu');
  if (g4JcEl) g4JcEl.textContent = demoMode ? '14.2 / 40.0 Cap' : '—';
  const opusEl = document.getElementById('opus-health-strip');
  if (opusEl) opusEl.style.display = demoMode ? '' : 'none';
  const bktEl = document.getElementById('lc-bucket-grid');
  if (bktEl) bktEl.style.display = demoMode ? '' : 'none';
  const trgEl = document.getElementById('lc-triage-row');
  if (trgEl) trgEl.style.display = demoMode ? 'flex' : 'none';
  const msbEl = document.getElementById('lc-mslot-boot');
  if (msbEl) msbEl.innerHTML = demoMode ? '.mslot Boot: <b class="a">3.5–4.9s</b> · Spilled: <b>11</b>' : '';
  updateBundleModalMeta();

  // Local rig real VRAM + GPU Silicon readout
  const lUsedG = eng.vram_total_mib ? (eng.vram_used_mib/1024) : (demoMode ? 20.97 : 0);
  const lTotG = eng.vram_total_mib ? (eng.vram_total_mib/1024) : (demoMode ? 24.0 : 0);
  const g3 = demoMode
    ? { available:true, gpu_util_pct:enginePaused?94:34, temp_edge_c:61, power_w:185, sclk_mhz:2480 }
    : (liveGpu || { available:false, duty_busy_pct:eng.busy?100:0 });
  document.getElementById('loc-vram-val').textContent = lTotG > 0 ? `${lUsedG.toFixed(2)} / ${lTotG.toFixed(1)} GiB` : '— / — GiB';
  setHtml(document.getElementById('loc-vram-seg'), segHtml(lTotG>0 ? Math.round((lUsedG/lTotG)*12) : 0, 12, enginePaused?'a':'b'));
  if (g3.available) {
    const gu = Math.round(Number(g3.gpu_util_pct || 0));
    document.getElementById('loc-gpu-val').textContent = `${gu}% · ${g3.sclk_mhz||0}MHz`;
    setHtml(document.getElementById('loc-gpu-seg'), segHtml(Math.round((gu/100)*12), 12, enginePaused?'a':'g'));
    document.getElementById('loc-temp-val').textContent = `${Math.round(g3.temp_edge_c||0)}°C · ${Math.round(g3.power_w||0)} W`;
  } else {
    document.getElementById('loc-gpu-val').textContent = eng.busy ? 'ACTIVE' : 'IDLE';
    setHtml(document.getElementById('loc-gpu-seg'), segHtml(eng.busy?9:2, 12, enginePaused?'a':'g'));
    document.getElementById('loc-temp-val').textContent = `DUTY ${Math.round(Number(g3.duty_busy_pct||0))}%`;
  }
  document.getElementById('loc-mode-sub').textContent = localOnly ? '100% offline · 0 € · 0 CU' : 'Inference active · 0 CU';
  document.getElementById('loc-cpu-val').textContent = demoMode ? '18% · 28.4 GiB' : (eng.prefix_max_slots ? `Ring ${eng.prefix_live_slots}/${eng.prefix_max_slots}` : '—');
  setHtml(document.getElementById('loc-ram-seg'), segHtml(demoMode ? 5 : (eng.prefix_max_slots ? Math.round((eng.prefix_live_slots/eng.prefix_max_slots)*12) : 0), 12, 'b'));

  // Staging card
  document.getElementById('lc-sessions').textContent = demoMode ? '14 / 312' : (stg && stg.sessions != null ? String(stg.sessions) : '—');
  document.getElementById('lc-gold').textContent = demoMode ? '888' : (stg && stg.gold_episodes != null ? String(stg.gold_episodes) : '—');
  document.getElementById('lc-fixes').textContent = demoMode ? '163' : (stg && stg.mistake_fix_pairs != null ? String(stg.mistake_fix_pairs) : '—');
  document.getElementById('lc-parquet').textContent = demoMode ? '27 · 84.2M' : (stg && stg.parquet_mb != null ? `${stg.parquet_mb}M` : '—');

  // Canary card
  document.getElementById('lc-canary-big').textContent = demoMode ? '64 / 64' : (can && can.passed != null ? `${can.passed} / ${can.total||64}` : '—');
  document.getElementById('lc-canary-lbl').textContent = demoMode ? 'PASS' : (can && can.status ? String(can.status).toUpperCase() : 'NO REPORT');
  document.getElementById('lc-canary-term').textContent = demoMode ? 'Term: 99.6%' : (can && can.term_pct != null ? `Term: ${can.term_pct}%` : 'Term: —');
  document.getElementById('lc-canary-kl').textContent = demoMode ? 'KL: 0.008' : (can && can.kl != null ? `KL: ${can.kl}` : 'KL: —');
  document.getElementById('lc-bpb-badge').textContent = demoMode ? 'BPB: -0.042 ✓' : (can && can.git_diff_bpb != null ? `BPB: ${can.git_diff_bpb}` : 'BPB: —');

  const CANARY_DOMAINS = demoMode
    ? [{label:'Math',pass:16,total:16,cls:'on'},{label:'Code',pass:16,total:16,cls:'on'},{label:'DE Prose',pass:16,total:16,cls:'on'},{label:'Abstention',pass:8,total:8,cls:'b-on'},{label:'Control IDs',pass:8,total:8,cls:'b-on'}]
    : (can && Array.isArray(can.domains) ? can.domains : []);
  document.getElementById('canary-bars').innerHTML = CANARY_DOMAINS.length > 0
    ? CANARY_DOMAINS.map(d => `<div class="dom-row"><span style="color:#d8e5e0">${esc(d.label)}</span><div class="dom-leds">${Array.from({length:16},(_,i)=>i>=d.total?'<div class="dled unused"></div>':`<div class="dled ${i<d.pass?(d.cls === 'b-on' ? 'b-on' : 'on'):''}"></div>`).join('')}</div><span style="text-align:right;font-weight:700;color:#5bf578">${d.pass}/${d.total}</span></div>`).join('')
)MS_UI_17B";
        s += R"MS_UI_18(    : '<div style="font-size:7.5px;color:#8fa19b;padding:8px;text-align:center">No test results yet</div>';

  // Consolidation + Hybrid-SSM bars
  setHtml(document.getElementById('consolidation-bar'), Array.from({length:24},(_,i)=>`<div class="pseg ${i<(demoMode?6:0)?'on':''}"></div>`).join(''));
  setHtml(document.getElementById('clean-slate-bar'), Array.from({length:22},(_,i)=>`<div class="pseg ${i<(eng.max_context?Math.round((eng.context_seq_len/eng.max_context)*22):(demoMode?10:0))?'hi':''}"></div>`).join(''));
  document.getElementById('lc-consol-txt').textContent = demoMode ? '12,480 / 50,000 = 25.0%' : '— / 50,000';
  document.getElementById('lc-prefix-slots').textContent = eng.prefix_max_slots ? `${eng.prefix_live_slots}/${eng.prefix_max_slots}` : (demoMode ? '184/542' : '—');
  document.getElementById('lc-statetier-pill').textContent = `STATETIER_INT8=${eng.statetier_int8 ? '1' : '0'}`;
  document.getElementById('lc-ctx-live').textContent = eng.max_context ? `${fmtTok(eng.context_seq_len)}/${fmtTok(eng.max_context)}` : (demoMode ? '43.6K/96K' : '—');

  // Presets panel
  const pc = document.getElementById('presets-container');
  const disAttr = readonly ? 'disabled title="Disabled by --living-core-readonly"' : '';
  if (localOnly) {
    setHtml(pc, `
      <div class="preset-group-hd"><span class="vram-tag"><span class="led g"></span>LIVE-PARALLEL (0 VRAM Conflict · 5 Jobs)</span><span style="font-size:6.8px;color:#93a59f">100% offline · 0 €</span></div>
      <div class="preset-grid-5">${LOCAL_PARALLEL.map(j=>`<button class="job-card ${selectedLocalPreset===j.id?'sel-g':''}" ${j.id==='harvest'?disAttr:''} onclick="selectedLocalPreset='${j.id}';if('${j.id}'==='harvest')queueLivingCoreAction('harvest',{action:'start',max_minutes:90,only_when_idle:true});renderTab3()"><div class="jc-title">${j.name}</div><div class="jc-sub">${j.sub}</div><div class="jc-cost free">${j.cost}</div></button>`).join('')}</div>
      <div class="preset-group-hd" style="margin-top:2px"><span class="vram-tag excl"><span class="led a"></span>EXKLUSIV-GPU (AUTO-PAUSE ENGINE · seq_len=2048)</span><span style="font-size:6.8px;color:#d6b87a">Triton 3.6+ Autotune · 0 €</span></div>
      <div class="preset-grid-3">${LOCAL_EXCL_JOBS.map(j=>`<button class="job-card ${selectedLocalExcl===j.id?'sel-a':''}" onclick="selectedLocalExcl='${j.id}';renderTab3()"><div class="jc-title">${j.name}</div><div class="jc-sub">${j.sub}</div><div class="jc-cost">${j.cost}</div></button>`).join('')}</div>
      <div class="excl-box" style="padding:4px 8px">
        <div style="font-size:7.2px;color:#e6d5b2"><b>ROCm GUARD:</b> <code>Triton 3.6+ Autotune</code> · no <code>64/64/64</code> clamp · no <code>expandable_segments=True</code>. Late-Blocks (6.4 GiB) or Full-Site (~21–22 GiB).</div>
        <button class="snes-btn primary-a" style="padding:4px 8px;font-size:7.6px" ${disAttr} onclick="queueLivingCoreAction('train-start',{backend:'local_rx7900xtx',job_type:selectedLocalExcl,max_cu_cap:0,auto_stop_on_finish:true,auto_import_canary:true})">⏸ QUEUE LOCAL TRAIN</button>
      </div>`);
  } else {
    setHtml(pc, `
      <div class="preset-group-hd"><span class="vram-tag cloud"><span class="led b"></span>LIVING CORE PRESETS (${isSsh?'SSH 96 GB':'COLAB G4'})</span><span style="font-size:7px;color:#93a59f">Same jobs also run locally (0 €)</span></div>
      <div class="preset-grid-4">${G4_LIVING_PRESETS.map(p=>`<button class="job-card ${selectedG4Preset===p.id?'sel':''}" onclick="selectedG4Preset='${p.id}';hardCap=${p.cap};renderTab3()"><div class="jc-title">${p.name}</div><div class="jc-sub">${p.sub}</div><div class="jc-cost">${p.cost}</div></button>`).join('')}</div>
      <div class="preset-group-hd" style="margin-top:2px"><span class="vram-tag excl"><span class="led a"></span>CORE v6/v7 FORGE PRESETS</span><span style="font-size:7px;color:#93a59f">Optional remote GPU</span></div>
      <div class="preset-grid-4">${G4_FORGE_PRESETS.map(p=>`<button class="job-card ${selectedG4Preset===p.id?'sel-a':''}" onclick="selectedG4Preset='${p.id}';hardCap=${p.cap};renderTab3()"><div class="jc-title">${p.name}</div><div class="jc-sub">${p.sub}</div><div class="jc-cost">${p.cost}</div></button>`).join('')}</div>
      <div class="safety-strip">
        <div class="sf-grp">
          <button class="cap-btn" onclick="hardCap=[25,40,60,140,200][([25,40,60,140,200].indexOf(hardCap)+1)%5];renderTab3()">Hard-Cap: ${hardCap} CU ▾</button>
          <button class="sf-toggle ${autoStop?'':'off'}" onclick="autoStop=!autoStop;renderTab3()">Auto-Stop: ${autoStop?'ON':'OFF'}</button>
          <button class="sf-toggle ${autoImport?'':'off'}" onclick="autoImport=!autoImport;renderTab3()">Canary-64: ${autoImport?'ON':'OFF'}</button>
        </div>
        <button class="snes-btn primary-b" style="padding:2px 8px;font-size:7.5px" ${disAttr} onclick="queueLivingCoreAction('train-start',{backend:remoteProvider==='ssh'?'ssh_remote':'colab_g4',job_type:selectedG4Preset,max_cu_cap:hardCap,auto_stop_on_finish:autoStop,auto_import_canary:autoImport})">▶ RUN ON ${isSsh?'SSH':'G4'}</button>
      </div>`);
  }

  // Active Run CRT + Sparkline
  const beBadge = document.getElementById('run-backend-badge');
  const stBadge = document.getElementById('run-stage-badge');
  const linesEl = document.getElementById('tail-log-lines');
  if (tl) {
    beBadge.className = 'pill-sm b-p';
    beBadge.textContent = (tl.backend || 'LOCAL').toUpperCase();
    document.getElementById('run-job-title').textContent = tl.job_title || tl.job_type || 'Training Job';
    stBadge.className = 'pill-sm g-p';
    stBadge.textContent = 'STAGE: ' + (tl.stage || tl.status || 'LIVE').toUpperCase();
    document.getElementById('rm-step').textContent = `${tl.step||0} / ${tl.total_steps||'—'}`;
    document.getElementById('rm-eta').textContent = tl.eta || '—';
    document.getElementById('rm-tps').textContent = tl.tokens_per_s ? `${tl.tokens_per_s} tok/s` : '—';
    document.getElementById('rm-lr').textContent = tl.lr || '—';
    document.getElementById('rm-loss').textContent = tl.loss != null ? Number(tl.loss).toFixed(3) : '—';
    document.getElementById('rm-kl').textContent = tl.kl != null ? Number(tl.kl).toFixed(3) : '—';
    drawDualSparkline(Array.isArray(tl.loss_history)?tl.loss_history:null, Array.isArray(tl.kl_history)?tl.kl_history:null);
    const logs = Array.isArray(tl.last_log_lines) ? tl.last_log_lines : [];
    linesEl.innerHTML = logs.length > 0 ? logs.slice(0, tailExpanded ? 24 : 4).map(esc).join('<br>') : '<span class="ts">No log lines yet</span>';
  } else if (demoMode) {
    const rd = G4_RUN_DATA[selectedG4Preset] || G4_RUN_DATA.slot1_dt;
    beBadge.className = localOnly ? 'pill-sm g-p' : 'pill-sm b-p';
    beBadge.textContent = localOnly ? 'LOCAL 100% OFFLINE' : (isSsh ? 'SSH GPU 96 GB' : 'COLAB G4');
    document.getElementById('run-job-title').textContent = localOnly ? 'Standalone Ready — 0 € Local Training (Remote GPU: OFFLINE)' : rd.title;
    stBadge.className = 'pill-sm g-p';
    stBadge.textContent = localOnly ? 'SOVEREIGN · 0 CLOUD' : rd.stage;
    document.getElementById('rm-step').textContent = localOnly ? '14 / 312 sess' : rd.step;
    document.getElementById('rm-eta').textContent = localOnly ? '0m' : rd.eta;
    document.getElementById('rm-tps').textContent = localOnly ? '296.8 tok/s' : rd.tps;
    document.getElementById('rm-lr').textContent = localOnly ? '—' : rd.lr;
    document.getElementById('rm-loss').textContent = rd.loss[rd.loss.length-1].toFixed(3);
    document.getElementById('rm-kl').textContent = rd.kl[rd.kl.length-1].toFixed(3);
    drawDualSparkline(rd.loss, rd.kl);
    linesEl.innerHTML = '<span class="ts">[DEMO]</span> Dual-sparkline preview active';
  } else {
    beBadge.className = localOnly ? 'pill-sm g-p' : 'pill-sm';
    beBadge.textContent = localOnly ? 'LOCAL 100% OFFLINE' : 'NO REMOTE JOB';
    document.getElementById('run-job-title').textContent = 'Ready — no training_live_status.json active yet';
    stBadge.className = 'pill-sm';
    stBadge.textContent = readonly ? 'READ-ONLY' : 'IDLE';
    document.getElementById('rm-step').textContent = '—';
    document.getElementById('rm-eta').textContent = '—';
    document.getElementById('rm-tps').textContent = '—';
    document.getElementById('rm-lr').textContent = '—';
    document.getElementById('rm-loss').textContent = '—';
    document.getElementById('rm-kl').textContent = '—';
    drawDualSparkline(null, null);
    linesEl.innerHTML = '<span class="ts">Waiting for external trainer to write training_live_status.json...</span>';
  }
  linesEl.classList.toggle('expanded', tailExpanded);
  document.getElementById('tail-toggle-btn').textContent = tailExpanded ? '− COLLAPSE LOG' : '+ EXPAND LOG';

  // Fixed v4 bottom status strip for Standalone Local Offline vs Remote GPU modes!
  if (localOnly) {
    lcToast('STANDALONE LOCAL MODE · RX 7900 XTX (0 € · 0 CLOUD)');
  } else if (g4State === 'stopped') {
    lcToast('REMOTE GPU STOPPED · 0.00 CU/h · Local RX 7900 XTX serving');
  } else if (demoMode) {
    lcToast(`COMMAND CENTER DEMO · ${isSsh?'SSH 96 GB':'Colab G4'} monitored · Local RX 7900 XTX serving (0 CU)`);
  } else {
    lcToast(`REMOTE GPU ACTIVE · ${isSsh?'SSH 96 GB':'Colab G4'} monitored · Local RX 7900 XTX serving (0 CU)`);
  }
}

function setPreviewMode(m) {
  userPickedTarget = true;
  if (m === 'local') { t3Target = 'local'; g4State = 'stopped'; }
  else { t3Target = 'g4'; g4State = 'training'; }
  renderTab3();
}
function setTarget(t) { userPickedTarget = true; t3Target = t; renderTab3(); }
function setRemoteProvider(p) { remoteProvider = p; renderTab3(); }
function cycleG4State() { g4State = g4State === 'training' ? 'idle' : (g4State === 'idle' ? 'stopped' : 'training'); renderTab3(); }
function cycleCkptSync() { ckptStale = !ckptStale; renderTab3(); }
function stopG4Now() { queueLivingCoreAction('remote-stop', { provider: remoteProvider === 'ssh' ? 'ssh_remote' : 'colab_g4' }); }
function rollbackDelta() { queueLivingCoreAction('rollback', { slot: 1, target_version: 'v3' }); }

// ---------- Tab 4 Settings ----------
function buildSnippets() {
  const origin = window.location.origin;
  const modelId = (liveStats && liveStats.model_id) || (liveHealth && liveHealth.model_id) || 'nemochonk-nano-95b-a7b-preview';
  return {
    pi: JSON.stringify({
      provider: 'megaslot',
      baseUrl: origin + '/v1',
      api: 'anthropic-messages',
      model: modelId,
      apiKey: '$MEGASLOT_API_KEY'
    }, null, 2),
    claude: JSON.stringify({
      env: {
        ANTHROPIC_BASE_URL: origin,
        ANTHROPIC_AUTH_TOKEN: '$MEGASLOT_API_KEY',
        ANTHROPIC_MODEL: modelId,
        CLAUDE_CODE_ATTRIBUTION_HEADER: '0'
      }
    }, null, 2),
    curl: `curl ${origin}/v1/chat/completions \\\n  -H "Authorization: Bearer $MEGASLOT_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${modelId}","messages":[{"role":"user","content":"ping"}]}'`
  };
}
function renderSettings() {
  const s = liveStats, h = liveHealth, lc = liveLiving;
  document.getElementById('set-origin-badge').textContent = window.location.host || 'LOCAL';
  document.getElementById('set-endpoint-in').value = window.location.origin;
  document.getElementById('set-profile-chip').textContent = s ? `BACKEND: ${String(s.backend||'').toUpperCase()} (${s.vram?(s.vram.total_mib/1024).toFixed(1):'—'} GiB)` : 'BACKEND: —';
  document.getElementById('set-ctx-cap').textContent = s && s.context ? fmtTok(s.context.max_context) : '—';
  const kvRo = document.getElementById('set-kv-ro');
  if (kvRo) kvRo.textContent = (s && s.kv_cache) ? String(s.kv_cache) : '—';
  const stI8 = document.getElementById('set-st-i8');
  if (stI8) stI8.textContent = (s && s.statetier_int8 != null) ? (s.statetier_int8 ? 'ON' : 'OFF') : '—';
  const turboRo = document.getElementById('set-turbo-ro');
  if (turboRo) turboRo.textContent = (s && s.drafter) ? String(s.drafter).toUpperCase() : '—';
  const mtpK = document.getElementById('set-mtp-k');
  if (mtpK) mtpK.textContent = (s && s.mtp_draft_k != null) ? String(s.mtp_draft_k) : ((h && h.mtp_draft_k != null) ? String(h.mtp_draft_k) : '—');
  document.getElementById('set-verify-k').textContent = s && s.verify_k_max != null ? String(s.verify_k_max) : (h && h.verify_k_max != null ? String(h.verify_k_max) : '—');
  const vCap = document.getElementById('set-verify-cap');
  if (vCap) vCap.textContent = (s && s.verify_capacity != null) ? String(s.verify_capacity) : ((h && h.verify_capacity != null) ? String(h.verify_capacity) : '—');
  const clmRo = document.getElementById('set-clm-ro');
  if (clmRo) clmRo.textContent = liveClm ? (liveClm.enabled ? 'ENABLED' : 'OFF') : '—';
  document.getElementById('set-clm-hot').value = (liveClm && liveClm.clm_path) || '(not set)';
  document.getElementById('set-clm-cold').value = (liveClm && liveClm.clm_cold_path) || '(not set)';
  document.getElementById('set-lc-dir').value = (lc && lc.living_core_dir) || 'data/living_core';
  const rc = (liveConfig && liveConfig.config) || null;
  const lcRo = !!((lc && lc.readonly) || (rc && rc.living_core_readonly));
  document.getElementById('set-lc-mode').innerHTML = `<b>${lcRo ? 'READ-ONLY' : 'R/W'}</b>`;
  const roBtn = document.getElementById('cfg-lc-ro-btn');
  if (roBtn) {
    roBtn.textContent = lcRo ? 'LOCKED (RO)' : 'LOCK RO';
    roBtn.disabled = lcRo;
    roBtn.classList.toggle('locked', lcRo);
  }
  if (rc) {
    document.querySelectorAll('#cfg-turbo-sel button').forEach(b => b.classList.toggle('active', Number(b.dataset.turbo) === Number(rc.turbo)));
    const evTr = document.getElementById('cfg-evict-track');
    if (evTr) evTr.classList.toggle('on', !!rc.evict);
    const csTr = document.getElementById('cfg-clm-spec-track');
    if (csTr) csTr.classList.toggle('on', !!rc.clm_spec);
)MS_UI_18";
        s += R"MS_UI_19(    const caTr = document.getElementById('cfg-clm-autosave-track');
    if (caTr) caTr.classList.toggle('on', !!rc.clm_autosave);
    document.querySelectorAll('#effort-sel button').forEach(b => b.classList.toggle('active', b.dataset.effort === rc.default_effort));
    document.querySelectorAll('#effort-mode-sel button').forEach(b => b.classList.toggle('active', b.dataset.emode === rc.effort_switch_mode));
    const tbVal = Number(rc.think_budget || 0);
    document.getElementById('budget-val').textContent = tbVal <= 0 ? 'OFF (Unlim.)' : tbVal + 't';
    document.querySelectorAll('#budget-sel button').forEach(b => {
      const want = tbVal <= 0 ? 'OFF' : String(tbVal);
      b.classList.toggle('active', b.textContent.trim() === want);
    });
  }
  const loraSel = document.getElementById('cfg-pinned-lora');
  if (loraSel && loraSel !== document.activeElement) {
    const lnames = (s && Array.isArray(s.runtime_loras)) ? s.runtime_loras : [];
    const curPin = (rc && rc.pinned_lora) || '';
    const wantOpts = ['<option value="">(none / auto)</option>'].concat(lnames.map(n => `<option value="${esc(n)}">${esc(n)}</option>`)).join('');
    if (loraSel.innerHTML !== wantOpts) loraSel.innerHTML = wantOpts;
    loraSel.value = curPin;
  }
  const sp = (liveConfig && liveConfig.spill) || null;
  const spPath = document.getElementById('cfg-spill-path');
  const spIn = document.getElementById('cfg-spill-limit');
  const spPrev = document.getElementById('cfg-spill-preview');
  if (sp && sp.enabled) {
    if (spPath) spPath.textContent = 'Path: ' + (sp.dir || '(boot flag)');
    if (spIn && spIn !== document.activeElement && rc && rc.spill_limit_gib > 0) {
      spIn.value = String(rc.spill_limit_gib);
    }
    const usedG = (Number(sp.used_bytes || 0) / (1024*1024*1024)).toFixed(1);
    const ageD = sp.oldest_unix > 0 ? Math.max(0, Math.round((Date.now()/1000 - sp.oldest_unix) / 86400)) : 0;
    if (spPrev && !spPrev.dataset.customPreview) {
      spPrev.textContent = `${usedG} GiB used · ${sp.session_count||0} sessions · oldest ${ageD}d ago`;
    }
  } else if (demoMode && spPrev) {
    if (spPath) spPath.textContent = 'Path: /mnt/nvme/megaslot-cache';
    if (!spPrev.dataset.customPreview) {
      spPrev.textContent = '62 GiB used · 14 sessions · oldest 12d ago → 50 GiB would delete 4 sessions (17 GiB)';
    }
  }
  const kvHostChip = document.getElementById('set-kvhost-chip');
  if (kvHostChip) kvHostChip.style.display = demoMode ? '' : 'none';
  const idxInt4Chip = document.getElementById('set-idxint4-chip');
  if (idxInt4Chip) idxInt4Chip.style.display = demoMode ? '' : 'none';
  const tbBadge = document.getElementById('set-turbo-badge');
  if (tbBadge) tbBadge.textContent = demoMode ? 'FastMTP-v6 + 1.5M LoRA' : ((s && s.drafter) || '—');
  document.getElementById('set-uptime-chip').textContent = s ? 'Uptime: ' + fmtUptime(s.uptime_s) : 'Uptime: —';
  const ak = document.getElementById('set-api-key');
  if (ak && ak !== document.activeElement) ak.value = uiCfg.apiKey || '';
  applyUiScale();
  document.getElementById('api-snippet').textContent = buildSnippets()[curSnippet];
}

async function postLiveConfig(patch, okLabel) {
  if (demoMode) {
    if (!liveConfig) liveConfig = { config: { turbo:2, evict:true, clm_spec:true, clm_autosave:true, think_budget:0, default_effort:'high', effort_switch_mode:'exact', spill_limit_gib:100, pinned_lora:'', living_core_readonly:false } };
    if (patch.living_core_readonly === false && liveConfig.config.living_core_readonly) {
      setToast('Blocked: living_core_readonly is one-way', 5000);
      return;
    }
    Object.assign(liveConfig.config, patch);
    setToast('DEMO config updated: ' + (okLabel || JSON.stringify(patch)), 5000);
    renderSettings();
    fxSwitches();
    fxSaved('set-toast', 'view-settings');
    return;
  }
  try {
    const resp = await fetch('/api/config', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(patch)
    });
    const j = await resp.json().catch(() => ({}));
    if (!resp.ok || !j.ok) {
      setToast(`Config rejected (HTTP ${resp.status}): ${j.error || 'error'}`, 5000);
      return;
    }
    liveConfig = j;
    const spPrev = document.getElementById('cfg-spill-preview');
    if (spPrev) delete spPrev.dataset.customPreview;
    setToast('LIVE config applied: ' + (okLabel || 'OK'), 5000);
    toast('LIVE config applied: ' + (okLabel || 'OK'), 4000);
    renderAll();
    fxSaved('set-toast', 'view-settings');
  } catch (e) {
    setToast('Config update error: ' + e.message, 5000);
  }
}

function setLiveTurbo(v) { postLiveConfig({ turbo: v }, 'T' + v); }
function setLiveEffort(ef) { postLiveConfig({ default_effort: ef }, 'effort=' + ef); }
function setEffortSwitchMode(em) { postLiveConfig({ effort_switch_mode: em }, 'switch=' + em); }
function setPinnedLoraLive(name) { postLiveConfig({ pinned_lora: name }, 'pinned=' + (name || 'none')); }
function toggleLiveCfgBool(field) {
  const cur = liveConfig && liveConfig.config ? !!liveConfig.config[field] : true;
  const patch = {}; patch[field] = !cur;
  postLiveConfig(patch, `${field}=${!cur ? 'ON' : 'OFF'}`);
}
function lockLivingCoreReadonly() {
  postLiveConfig({ living_core_readonly: true }, 'living_core_readonly=LOCKED');
}
function previewSpillLimitLive() {
  const inEl = document.getElementById('cfg-spill-limit');
  const pvEl = document.getElementById('cfg-spill-preview');
  if (!inEl || !pvEl) return;
  const lim = Number(inEl.value);
  if (!(lim >= 1 && lim <= 16384)) {
    pvEl.dataset.customPreview = '1';
    pvEl.textContent = 'Enter a limit in [1, 16384] GiB';
    return;
  }
  if (demoMode) {
    pvEl.dataset.customPreview = '1';
    pvEl.textContent = lim < 62 ? `62 GiB used · 14 sessions → ${lim} GiB would delete 4 sessions (17 GiB)` : `62 GiB used · 14 sessions → ${lim} GiB keeps all sessions`;
    return;
  }
  if (spillPreviewTimer) clearTimeout(spillPreviewTimer);
  spillPreviewTimer = setTimeout(async () => {
    try {
      const resp = await fetch(`/api/config/spill-preview?limit_gib=${encodeURIComponent(lim)}`, { headers: authHeaders(), cache: 'no-store' });
      const j = await resp.json().catch(() => ({}));
      if (!resp.ok || !j.ok) return;
      const usedG = (Number(j.used_bytes || 0) / (1024*1024*1024)).toFixed(1);
      const freeG = (Number(j.would_free_bytes || 0) / (1024*1024*1024)).toFixed(1);
      const ageD = j.oldest_unix > 0 ? Math.max(0, Math.round((Date.now()/1000 - j.oldest_unix) / 86400)) : 0;
      pvEl.dataset.customPreview = '1';
      pvEl.textContent = j.enabled
        ? `${usedG} GiB used · ${j.session_count||0} sessions · oldest ${ageD}d ago → ${lim} GiB would delete ${j.would_delete_sessions||0} sessions (${freeG} GiB)`
        : 'SSD spill disabled at boot';
    } catch (_) {}
  }, 150);
}
function applySpillLimitLive() {
  const inEl = document.getElementById('cfg-spill-limit');
  const lim = inEl ? Math.round(Number(inEl.value)) : 0;
  if (!(lim >= 1 && lim <= 16384)) { setToast('Invalid SSD limit GiB', 5000); return; }
  postLiveConfig({ spill_limit_gib: lim }, `spill=${lim} GiB`);
}
function pickSeg(btn, name) {
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  setToast(`${name} set to ${btn.textContent.trim()}`);
}
function setBudget(val, btn) {
  pickSeg(btn, '--think-budget');
  const num = val === 'OFF' ? 0 : parseInt(val, 10);
  uiCfg.thinkBudget = num <= 0 ? -1 : num;
  document.getElementById('budget-val').textContent = num <= 0 ? 'OFF (Unlim.)' : num + 't';
  saveCfgLocal();
  postLiveConfig({ think_budget: num }, 'think_budget=' + (num <= 0 ? 'OFF' : num));
}
function setSampling(mode, btn) {
  pickSeg(btn, 'Sampling Preset');
  uiCfg.temp = mode === 'code' ? 0.0 : 1.0;
  uiCfg.topP = mode === 'code' ? 1.0 : 0.95;
  uiCfg.minP = mode === 'code' ? 0.0 : 0.005;
  document.getElementById('s-temp').textContent = uiCfg.temp.toFixed(2);
  document.getElementById('s-topp').textContent = uiCfg.topP.toFixed(2);
  document.getElementById('s-minp').textContent = uiCfg.minP.toFixed(3);
  saveCfgLocal();
}
function flipToggle(btn, name) {
  const tr = btn.querySelector('.tsw-track');
  tr.classList.toggle('on');
  setToast(`${name}: ${tr.classList.contains('on') ? 'ENABLED' : 'DISABLED'}`);
}
function showSnippet(k, btn) {
  curSnippet = k;
  document.querySelectorAll('.sn-tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('api-snippet').textContent = buildSnippets()[k];
}
function copyText(text, btn) {
  const s = String(text == null ? '' : text);
  const msg = (typeof btn === 'string' && btn) ? btn : 'Copied to clipboard';
  const targetBtn = (btn && typeof btn === 'object' && 'textContent' in btn) ? btn : null;
  const finish = ok => {
    const out = ok ? msg : 'Copy failed — select text manually';
    if (curTab === 'living' && typeof lcToast === 'function') lcToast(out, 4000);
    else if (curTab === 'settings' && typeof setToast === 'function') setToast(out, 4000);
    else if (typeof toast === 'function') toast(out, 4000);
    if (targetBtn) {
      const orig = targetBtn.dataset.origLabel || targetBtn.textContent;
      targetBtn.dataset.origLabel = orig;
      targetBtn.textContent = ok ? 'COPIED!' : 'COPY FAILED';
      clearTimeout(targetBtn._cpTimer);
      targetBtn._cpTimer = setTimeout(() => { targetBtn.textContent = orig; }, 1400);
    }
  };
  const fallback = () => {
    let ok = false;
    const prev = document.activeElement;
    const ta = document.createElement('textarea');
    ta.value = s;
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0;pointer-events:none';
    document.body.appendChild(ta);
    try {
      ta.focus({ preventScroll: true });
      ta.select();
      if (ta.setSelectionRange) ta.setSelectionRange(0, s.length);
      ok = !!(document.execCommand && document.execCommand('copy'));
    } catch (_) {
      ok = false;
    } finally {
      document.body.removeChild(ta);
      if (prev && prev.focus) { try { prev.focus({ preventScroll: true }); } catch (_) {} }
    }
    finish(ok);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(s).then(() => finish(true), fallback);
  } else {
    fallback();
  }
}
function copySnippet() {
  const txt = buildSnippets()[curSnippet];
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(txt).catch(()=>{});
  setToast(`Copied ${curSnippet} snippet for ${window.location.origin}`);
}
function saveSettings() {
  const prevKey = uiCfg.apiKey || '';
  const ak = document.getElementById('set-api-key');
  if (ak) uiCfg.apiKey = ak.value || '';
  saveCfgLocal();
  if (uiCfg.apiKey !== prevKey && !demoMode) {
    connectSseStream();
  }
  setToast('UI settings saved to localStorage');
  fxSaved('set-toast', 'view-settings');
}

function renderAll() {
  renderCircuitBreakers();
  renderActiveCtlAndXray();
  renderSlotsAndShelves();
  renderCoreAndTelemetry();
  renderGpuTelemetry();
  renderLedgerStrips();
  renderDecensorSwitch();
  renderOpsdcControls();
  renderMultiBatchStrips();
  renderSessionViews();
  renderTab3();
  renderSettings();
  fxSync();
  fxSyncCoreOffline(!demoMode && !liveHealth);
}

function renderStudioLink() {
  const a = document.getElementById('top-studio-link');
  const l = document.getElementById('top-studio-led');
  const t = document.getElementById('top-studio-txt');
  if (!a) return;
  a.href = liveStudioUrl;
  a.classList.toggle('online', studioOnline);
  if (l) l.className = 'led ' + (studioOnline ? 'g' : '');
  if (t) t.textContent = 'STUDIO CHAT';
  a.title = studioOnline ? ('Switch to MegaSlot Studio Chat (' + liveStudioUrl + ')') : 'Run start_megaslot.ps1 to enable Studio Chat';
  if (!a.dataset.chFlipBound) {
    a.dataset.chFlipBound = '1';
    a.addEventListener('click', ev => {
      if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey || ev.button !== 0) return;
      ev.preventDefault();
      fxNavigateSameTab(a.href);
    });
  }
}

async function probeStudioChat() {
  if (studioProbeInFlight || document.hidden) return;
  studioProbeInFlight = true;
  const ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
  const tm = ctrl ? setTimeout(() => ctrl.abort(), 1500) : null;
  try {
    const url = liveStudioUrl.replace(/\/+$/, '') + '/health';
    const r = await fetch(url, { method: 'GET', cache: 'no-store', signal: ctrl ? ctrl.signal : undefined });
    studioOnline = !!r.ok;
  } catch (_) {
    studioOnline = false;
  } finally {
    if (tm) clearTimeout(tm);
    studioProbeInFlight = false;
    renderStudioLink();
  }
}

(function init() {
  const p = new URLSearchParams(location.search);
  const mode = p.get('mode'), tab = p.get('tab'), hash = (location.hash || '').replace('#', '');
  if (p.get('demo') === '1') {
    demoMode = true;
    const b = document.getElementById('btn-demo-toggle');
    if (b) { b.classList.add('on'); b.textContent = 'DEMO PREVIEW: ON'; }
  }
  if (p.get('preview') === 'g4') { t3Target = 'g4'; g4State = 'training'; userPickedTarget = true; }
  else if (p.get('preview') === 'local') { t3Target = 'local'; g4State = 'stopped'; userPickedTarget = true; }
  if (mode === 'monitor2' || tab === 'monitor2' || hash === 'monitor2') setTab('monitor2');
  else if (tab === 'living' || hash === 'living') setTab('living');
  else if (tab === 'settings' || hash === 'settings') setTab('settings');
  else setTab('console');
  bindAutoScrollListener(document.getElementById('session-log'));
  bindAutoScrollListener(document.getElementById('m2-pi-stream'));
  renderAutoScrollButtons();
  applyUiScale();
  playFx(document.querySelector('.view.active .crt-screen, .view.active .cockpit-crt'), 'power-on');
  pollOnce();
  probeStudioChat();
  setInterval(probeStudioChat, 10000);
})();
</script>
</body>
</html>
)MS_UI_19";
        return s;
    }();
    return kHtml;
}

} // namespace hf
