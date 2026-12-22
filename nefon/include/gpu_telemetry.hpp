#pragma once

#include "env_compat.hpp"
#include <json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace hf {

// Header-only, zero-sync, 1 Hz GPU silicon telemetry monitor.
// ZERO fork() / system() / popen(), ZERO GPU device synchronizations.
//
// Sources (auto-selected in priority order):
//   1. Explicit WSL2/Windows ADL2 bridge JSON file (--gpu-telemetry-file / MEGASLOT_GPU_TELEMETRY_FILE)
//   2. Native Linux AMD ROCm sysfs (/sys/class/drm/card*/device/ + hwmon/)
//   3. Native Linux / WSL2 NVIDIA CUDA NVML (optional dlopen("libnvidia-ml.so.1"))
//   4. Auto-probed bridge JSON (<living-core-dir>/gpu_telemetry.json, /tmp/megaslot_gpu_telemetry.json)
//   5. Honest fallback: source="duty_est", available=false, rolling 2s active-request duty_busy_pct
class GpuTelemetryMonitor {
public:
    static constexpr int64_t kMaxSampleAgeMs = 5000;
    static constexpr int64_t kDutyWindowMs = 2000;
    static constexpr int kPollIntervalMs = 1000;

    struct Snapshot {
        bool available = false;
        std::string source = "duty_est"; // "sysfs"|"nvml"|"adl_bridge"|"duty_est"
        std::string gpu_name;
        double gpu_util_pct = 0.0;
        double mem_util_pct = 0.0;
        int sclk_mhz = 0;
        int mclk_mhz = 0;
        double power_w = 0.0;
        double temp_edge_c = 0.0;
        double temp_hotspot_c = 0.0;
        double temp_vram_c = 0.0;
        int fan_rpm = 0;
        double fan_pct = 0.0;
        double duty_busy_pct = 0.0;
        int64_t sample_age_ms = 0;

        nlohmann::json to_json() const {
            return {
                {"available", available},
                {"source", source},
                {"gpu_name", gpu_name},
                {"gpu_util_pct", std::round(gpu_util_pct * 10.0) / 10.0},
                {"mem_util_pct", std::round(mem_util_pct * 10.0) / 10.0},
                {"sclk_mhz", sclk_mhz},
                {"mclk_mhz", mclk_mhz},
                {"power_w", std::round(power_w * 10.0) / 10.0},
                {"temp_edge_c", std::round(temp_edge_c * 10.0) / 10.0},
                {"temp_hotspot_c", std::round(temp_hotspot_c * 10.0) / 10.0},
                {"temp_vram_c", std::round(temp_vram_c * 10.0) / 10.0},
                {"fan_rpm", fan_rpm},
                {"fan_pct", std::round(fan_pct * 10.0) / 10.0},
                {"duty_busy_pct", std::round(duty_busy_pct * 10.0) / 10.0},
                {"sample_age_ms", sample_age_ms}
            };
        }
    };

    GpuTelemetryMonitor(std::string bridge_file = {},
                        std::string living_core_dir = {},
                        std::string pci_bus_id = {})
        : explicit_bridge_file_(std::move(bridge_file)),
          living_core_dir_(std::move(living_core_dir)),
          pci_bus_id_(std::move(pci_bus_id)) {
        if (explicit_bridge_file_.empty()) {
            if (const char* env_f = hf::env::get("NEFON_GPU_TELEMETRY_FILE"); env_f && env_f[0] != '\0') {
                explicit_bridge_file_ = env_f;
            }
        }
    }

    ~GpuTelemetryMonitor() {
        stop();
        unload_nvml();
    }

    GpuTelemetryMonitor(const GpuTelemetryMonitor&) = delete;
    GpuTelemetryMonitor& operator=(const GpuTelemetryMonitor&) = delete;

    void configure(std::string bridge_file, std::string living_core_dir, std::string pci_bus_id) {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        if (!bridge_file.empty()) {
            explicit_bridge_file_ = std::move(bridge_file);
        } else if (const char* env_f = hf::env::get("NEFON_GPU_TELEMETRY_FILE"); env_f && env_f[0] != '\0') {
            explicit_bridge_file_ = env_f;
        }
        living_core_dir_ = std::move(living_core_dir);
        pci_bus_id_ = std::move(pci_bus_id);
        sysfs_resolved_ = false;
        sysfs_device_dir_.clear();
        sysfs_hwmon_dir_.clear();
    }

    void set_bridge_file(std::string path) {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        explicit_bridge_file_ = std::move(path);
    }

    void set_living_core_dir(std::string dir) {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        living_core_dir_ = std::move(dir);
    }

    void set_pci_bus_id(std::string bus_id) {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        pci_bus_id_ = std::move(bus_id);
        sysfs_resolved_ = false;
    }

    void set_busy(bool busy) noexcept {
        const int64_t tnow = steady_now_ms();
        std::lock_guard<std::mutex> lk(duty_mtx_);
        if (busy == duty_active_) return;
        if (busy) {
            duty_active_ = true;
            duty_start_ms_ = tnow;
        } else {
            duty_active_ = false;
            if (tnow > duty_start_ms_) {
                duty_intervals_.emplace_back(duty_start_ms_, tnow);
            }
            prune_duty_locked(tnow);
        }
    }

    double current_duty_busy_pct() const noexcept {
        return compute_duty_pct(steady_now_ms());
    }

    void start() {
        std::lock_guard<std::mutex> lk(run_mtx_);
        if (worker_.joinable()) return;
        stop_flag_.store(false, std::memory_order_release);
        worker_ = std::thread([this]() {
            sample_now();
            std::unique_lock<std::mutex> ulk(run_mtx_);
            while (!stop_flag_.load(std::memory_order_acquire)) {
                run_cv_.wait_for(ulk, std::chrono::milliseconds(kPollIntervalMs), [this]() {
                    return stop_flag_.load(std::memory_order_acquire);
                });
                if (stop_flag_.load(std::memory_order_acquire)) break;
                ulk.unlock();
                sample_now();
                ulk.lock();
            }
        });
    }

    void stop() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(run_mtx_);
            stop_flag_.store(true, std::memory_order_release);
            run_cv_.notify_all();
            if (worker_.joinable()) {
                to_join = std::move(worker_);
            }
        }
        if (to_join.joinable()) {
            to_join.join();
        }
    }

    void sample_now() {
        std::string explicit_file;
        std::string lc_dir;
        std::string pci_bus;
        {
            std::lock_guard<std::mutex> lk(cfg_mtx_);
            explicit_file = explicit_bridge_file_;
            lc_dir = living_core_dir_;
            pci_bus = pci_bus_id_;
        }

        const int64_t now_epoch = epoch_now_ms();
        const double duty_pct = compute_duty_pct(steady_now_ms());
        Snapshot snap;
        snap.duty_busy_pct = duty_pct;

        bool ok = false;
        // 1. Explicit bridge JSON file (highest priority when user configured it).
        if (!explicit_file.empty()) {
            ok = read_bridge_file(explicit_file, now_epoch, snap);
        }

        // 2. Native Linux AMD ROCm sysfs.
        if (!ok) {
            ok = read_linux_amd_sysfs(pci_bus, snap);
        }

        // 3. Native Linux / WSL2 NVIDIA CUDA NVML (optional dlopen).
        if (!ok) {
            ok = read_nvml(pci_bus, snap);
        }

        // 4. Auto-probed bridge JSON files (<living-core-dir>/gpu_telemetry.json, /tmp/megaslot_gpu_telemetry.json).
        if (!ok && !lc_dir.empty()) {
            ok = read_bridge_file((std::filesystem::path(lc_dir) / "gpu_telemetry.json").string(), now_epoch, snap);
        }
        if (!ok) {
#if !defined(_WIN32)
            ok = read_bridge_file("/tmp/megaslot_gpu_telemetry.json", now_epoch, snap);
#endif
        }

        if (!ok) {
            snap = Snapshot{};
            snap.available = false;
            snap.source = "duty_est";
            snap.duty_busy_pct = duty_pct;
            snap.sample_age_ms = 0;
        } else {
            snap.duty_busy_pct = duty_pct;
        }

        {
            std::lock_guard<std::mutex> lk(snap_mtx_);
            latest_ = std::move(snap);
        }
    }

    Snapshot snapshot() const {
        Snapshot copy;
        {
            std::lock_guard<std::mutex> lk(snap_mtx_);
            copy = latest_;
        }
        copy.duty_busy_pct = compute_duty_pct(steady_now_ms());
        return copy;
    }

    nlohmann::json to_json() const {
        return snapshot().to_json();
    }

    // Parse & validate an ADL2/bridge JSON payload; rejects stale readings (> max_age_ms).
    static bool parse_bridge_json(const std::string& raw,
                                  int64_t now_epoch_ms,
                                  Snapshot& out,
                                  int64_t max_age_ms = kMaxSampleAgeMs) {
        if (raw.empty() || raw.size() > 65536) return false;
        nlohmann::json j = nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
        if (!j.is_object()) return false;

        auto safe_llround = [](double v, int64_t& out_i) noexcept -> bool {
            if (!std::isfinite(v) || std::fabs(v) > 9e15) return false;
            out_i = static_cast<int64_t>(std::llround(v));
            return true;
        };
        auto safe_clamped_int = [&](double v, int lo, int hi) noexcept -> int {
            int64_t iv = 0;
            if (!safe_llround(v, iv)) return 0;
            return static_cast<int>(std::clamp<int64_t>(iv, lo, hi));
        };

        int64_t ts_ms = 0;
        bool has_ts = false;
        if (j.contains("ts_ms") && j["ts_ms"].is_number()) {
            has_ts = safe_llround(j["ts_ms"].get<double>(), ts_ms);
        } else if (j.contains("timestamp_ms") && j["timestamp_ms"].is_number()) {
            has_ts = safe_llround(j["timestamp_ms"].get<double>(), ts_ms);
        } else if (j.contains("ts_unix") && j["ts_unix"].is_number()) {
            const double tv = j["ts_unix"].get<double>();
            has_ts = std::isfinite(tv) && safe_llround(tv * 1000.0, ts_ms);
        } else if (j.contains("timestamp") && j["timestamp"].is_number()) {
            const double tv = j["timestamp"].get<double>();
            if (std::isfinite(tv)) {
                const double ms = (tv > 1e12) ? tv : (tv * 1000.0);
                has_ts = safe_llround(ms, ts_ms);
            }
        }
        if (!has_ts || ts_ms <= 0) return false;

        const int64_t raw_age = now_epoch_ms - ts_ms;
        if (raw_age > max_age_ms || raw_age < -10000) return false;

        auto num_or = [&](const char* k, double def_v = 0.0) -> double {
            auto it = j.find(k);
            if (it == j.end() || !it->is_number()) return def_v;
            const double v = it->get<double>();
            return std::isfinite(v) ? v : def_v;
        };

        Snapshot s;
        s.available = true;
        s.source = "adl_bridge";
        if (j.contains("gpu_name") && j["gpu_name"].is_string()) {
            s.gpu_name = j["gpu_name"].get<std::string>();
            if (s.gpu_name.size() > 128) s.gpu_name.resize(128);
        }
        s.gpu_util_pct = std::clamp(num_or("gpu_util_pct"), 0.0, 100.0);
        s.mem_util_pct = std::clamp(num_or("mem_util_pct"), 0.0, 100.0);
        s.sclk_mhz = safe_clamped_int(num_or("sclk_mhz"), 0, 100000);
        s.mclk_mhz = safe_clamped_int(num_or("mclk_mhz"), 0, 100000);
        s.power_w = std::max(0.0, num_or("power_w"));
        s.temp_edge_c = num_or("temp_edge_c");
        s.temp_hotspot_c = num_or("temp_hotspot_c");
        s.temp_vram_c = num_or("temp_vram_c");
        s.fan_rpm = safe_clamped_int(num_or("fan_rpm"), 0, 100000);
        s.fan_pct = std::clamp(num_or("fan_pct"), 0.0, 100.0);
        s.sample_age_ms = std::max<int64_t>(0, raw_age);
        out = std::move(s);
        return true;
    }

    static int64_t epoch_now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static int64_t steady_now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // Parse active '*' clock line from AMD sysfs pp_dpm_sclk / pp_dpm_mclk (e.g. "2: 2450Mhz *").
    static int parse_pp_dpm_active_mhz(std::string_view text) noexcept {
        size_t pos = 0;
        while (pos < text.size()) {
            size_t nl = text.find('\n', pos);
            std::string_view line = (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
            if (line.find('*') != std::string_view::npos) {
                size_t col = line.find(':');
                std::string_view rest = (col != std::string_view::npos) ? line.substr(col + 1) : line;
                int val = 0;
                bool in_num = false;
                for (char c : rest) {
                    if (c >= '0' && c <= '9') {
                        if (val > 100000) break;
                        val = val * 10 + (c - '0');
                        in_num = true;
                    } else if (in_num) {
                        break;
                    }
                }
                if (in_num && val > 0) return val;
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
        return 0;
    }

private:
    void prune_duty_locked(int64_t now_ms) const noexcept {
        const int64_t cutoff = now_ms - kDutyWindowMs;
        while (!duty_intervals_.empty() && duty_intervals_.front().second <= cutoff) {
            duty_intervals_.pop_front();
        }
    }

    double compute_duty_pct(int64_t now_ms) const noexcept {
        const int64_t cutoff = now_ms - kDutyWindowMs;
        std::lock_guard<std::mutex> lk(duty_mtx_);
        prune_duty_locked(now_ms);
        int64_t busy_ms = 0;
        for (const auto& iv : duty_intervals_) {
            const int64_t lo = std::max(iv.first, cutoff);
            const int64_t hi = std::min(iv.second, now_ms);
            if (hi > lo) busy_ms += (hi - lo);
        }
        if (duty_active_) {
            const int64_t lo = std::max(duty_start_ms_, cutoff);
            if (now_ms > lo) busy_ms += (now_ms - lo);
        }
        return std::clamp(100.0 * double(busy_ms) / double(kDutyWindowMs), 0.0, 100.0);
    }

    static bool read_small_text_file(const std::filesystem::path& path, std::string& out, size_t max_bytes = 65536) {
        out.clear();
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec) return false;
        const uintmax_t fsize = std::filesystem::file_size(path, ec);
        if (ec || fsize > max_bytes) return false;
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        std::string buf(max_bytes + 1, '\0');
        ifs.read(buf.data(), static_cast<std::streamsize>(max_bytes + 1));
        const std::streamsize n = ifs.gcount();
        if (n <= 0 || static_cast<size_t>(n) > max_bytes) return false;
        buf.resize(static_cast<size_t>(n));
        out = std::move(buf);
        return true;
    }

    static bool read_bridge_file(const std::string& path, int64_t now_epoch_ms, Snapshot& out) {
        if (path.empty()) return false;
        std::string raw;
        if (!read_small_text_file(std::filesystem::path(path), raw, 65536)) return false;
        return parse_bridge_json(raw, now_epoch_ms, out, kMaxSampleAgeMs);
    }

    static std::string trim_lc(std::string_view sv) {
        size_t b = 0, e = sv.size();
        while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
        std::string s(sv.substr(b, e - b));
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static bool read_int64_file(const std::filesystem::path& path, int64_t& out) {
        std::string s;
        if (!read_small_text_file(path, s, 4096)) return false;
        char* end = nullptr;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str()) return false;
        out = static_cast<int64_t>(v);
        return true;
    }

    bool read_linux_amd_sysfs(const std::string& pci_bus_id, Snapshot& out) {
#if !defined(__linux__)
        (void)pci_bus_id;
        (void)out;
        return false;
#else
        namespace fs = std::filesystem;
        std::string dev_dir;
        std::string hwmon_dir;
        {
            std::lock_guard<std::mutex> lk(cfg_mtx_);
            if (!sysfs_resolved_) {
                sysfs_resolved_ = true;
                sysfs_device_dir_.clear();
                sysfs_hwmon_dir_.clear();
                const std::string want_bus = trim_lc(pci_bus_id);
                std::error_code ec;
                const fs::path drm_root("/sys/class/drm");
                if (fs::is_directory(drm_root, ec) && !ec) {
                    std::string fallback_dev;
                    std::error_code it_ec;
                    for (fs::directory_iterator it(drm_root, it_ec), end; !it_ec && it != end; it.increment(it_ec)) {
                        std::error_code entry_ec;
                        const std::string name = it->path().filename().string();
                        if (name.rfind("card", 0) != 0) continue;
                        if (name.find('-') != std::string::npos) continue; // skip card0-DP-1 connectors
                        const fs::path dpath = it->path() / "device";
                        if (!fs::is_directory(dpath, entry_ec) || entry_ec) continue;
                        std::string vendor;
                        if (!read_small_text_file(dpath / "vendor", vendor, 4096)) continue;
                        if (trim_lc(vendor) != "0x1002") continue; // AMD
                        if (!fs::is_regular_file(dpath / "gpu_busy_percent", entry_ec) || entry_ec) continue;
                        if (!want_bus.empty()) {
                            std::string uevent;
                            if (read_small_text_file(dpath / "uevent", uevent, 4096)) {
                                if (trim_lc(uevent).find(want_bus) != std::string::npos) {
                                    sysfs_device_dir_ = dpath.string();
                                    break;
                                }
                            }
                        }
                        if (fallback_dev.empty()) fallback_dev = dpath.string();
                    }
                    if (sysfs_device_dir_.empty()) sysfs_device_dir_ = std::move(fallback_dev);
                    if (!sysfs_device_dir_.empty()) {
                        const fs::path hw_root = fs::path(sysfs_device_dir_) / "hwmon";
                        std::error_code hw_dir_ec;
                        if (fs::is_directory(hw_root, hw_dir_ec) && !hw_dir_ec) {
                            std::error_code hw_it_ec;
                            for (fs::directory_iterator it(hw_root, hw_it_ec), end; !hw_it_ec && it != end; it.increment(hw_it_ec)) {
                                std::error_code entry_ec;
                                if (it->path().filename().string().rfind("hwmon", 0) == 0 &&
                                    fs::is_directory(it->path(), entry_ec) && !entry_ec) {
                                    sysfs_hwmon_dir_ = it->path().string();
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            dev_dir = sysfs_device_dir_;
            hwmon_dir = sysfs_hwmon_dir_;
        }
        if (dev_dir.empty()) return false;

        int64_t busy = 0;
        if (!read_int64_file(fs::path(dev_dir) / "gpu_busy_percent", busy)) return false;

        Snapshot s;
        s.available = true;
        s.source = "sysfs";
        s.gpu_util_pct = std::clamp(double(busy), 0.0, 100.0);
        int64_t mem_busy = 0;
        if (read_int64_file(fs::path(dev_dir) / "mem_busy_percent", mem_busy)) {
            s.mem_util_pct = std::clamp(double(mem_busy), 0.0, 100.0);
        }
        std::string txt;
        if (read_small_text_file(fs::path(dev_dir) / "pp_dpm_sclk", txt, 4096)) {
            s.sclk_mhz = parse_pp_dpm_active_mhz(txt);
        }
        if (read_small_text_file(fs::path(dev_dir) / "pp_dpm_mclk", txt, 4096)) {
            s.mclk_mhz = parse_pp_dpm_active_mhz(txt);
        }
        if (read_small_text_file(fs::path(dev_dir) / "product_name", txt, 4096)) {
            while (!txt.empty() && std::isspace(static_cast<unsigned char>(txt.back()))) txt.pop_back();
            s.gpu_name = txt;
        }
        if (!hwmon_dir.empty()) {
            const fs::path hp(hwmon_dir);
            int64_t uw = 0;
            if (read_int64_file(hp / "power1_average", uw) || read_int64_file(hp / "power1_input", uw)) {
                s.power_w = double(uw) / 1e6;
            }
            int64_t mc = 0;
            if (read_int64_file(hp / "temp1_input", mc)) s.temp_edge_c = double(mc) / 1000.0;
            if (read_int64_file(hp / "temp2_input", mc)) s.temp_hotspot_c = double(mc) / 1000.0;
            if (read_int64_file(hp / "temp3_input", mc)) s.temp_vram_c = double(mc) / 1000.0;
            int64_t rpm = 0;
            if (read_int64_file(hp / "fan1_input", rpm)) s.fan_rpm = std::max(0, static_cast<int>(rpm));
            int64_t pwm = 0;
            if (read_int64_file(hp / "pwm1", pwm)) {
                s.fan_pct = std::clamp((double(pwm) / 255.0) * 100.0, 0.0, 100.0);
            }
        }
        s.sample_age_ms = 0;
        out = std::move(s);
        return true;
#endif
    }

#if defined(__linux__)
    struct NvmlUtil {
        unsigned int gpu;
        unsigned int memory;
    };
    using nvmlInitFn = int (*)();
    using nvmlShutdownFn = int (*)();
    using nvmlGetHandleByIdxFn = int (*)(unsigned int, void**);
    using nvmlGetHandleByPciFn = int (*)(const char*, void**);
    using nvmlGetNameFn = int (*)(void*, char*, unsigned int);
    using nvmlGetUtilFn = int (*)(void*, NvmlUtil*);
    using nvmlGetClockFn = int (*)(void*, int, unsigned int*);
    using nvmlGetPowerFn = int (*)(void*, unsigned int*);
    using nvmlGetTempFn = int (*)(void*, int, unsigned int*);
    using nvmlGetFanFn = int (*)(void*, unsigned int*);
#endif

    void unload_nvml() noexcept {
#if defined(__linux__)
        if (nvml_lib_) {
            if (nvml_shutdown_) (void)nvml_shutdown_();
            ::dlclose(nvml_lib_);
            nvml_lib_ = nullptr;
            nvml_dev_ = nullptr;
        }
#endif
    }

    bool read_nvml(const std::string& pci_bus_id, Snapshot& out) {
#if !defined(__linux__)
        (void)pci_bus_id;
        (void)out;
        return false;
#else
        std::lock_guard<std::mutex> lk(nvml_mtx_);
        if (!nvml_tried_) {
            nvml_tried_ = true;
            nvml_lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!nvml_lib_) return false;
            auto init_fn = reinterpret_cast<nvmlInitFn>(::dlsym(nvml_lib_, "nvmlInit_v2"));
            if (!init_fn) init_fn = reinterpret_cast<nvmlInitFn>(::dlsym(nvml_lib_, "nvmlInit"));
            nvml_shutdown_ = reinterpret_cast<nvmlShutdownFn>(::dlsym(nvml_lib_, "nvmlShutdown"));
            auto by_idx = reinterpret_cast<nvmlGetHandleByIdxFn>(::dlsym(nvml_lib_, "nvmlDeviceGetHandleByIndex_v2"));
            if (!by_idx) by_idx = reinterpret_cast<nvmlGetHandleByIdxFn>(::dlsym(nvml_lib_, "nvmlDeviceGetHandleByIndex"));
            auto by_pci = reinterpret_cast<nvmlGetHandleByPciFn>(::dlsym(nvml_lib_, "nvmlDeviceGetHandleByPciBusId_v2"));
            if (!by_pci) by_pci = reinterpret_cast<nvmlGetHandleByPciFn>(::dlsym(nvml_lib_, "nvmlDeviceGetHandleByPciBusId"));
            nvml_get_name_ = reinterpret_cast<nvmlGetNameFn>(::dlsym(nvml_lib_, "nvmlDeviceGetName"));
            nvml_get_util_ = reinterpret_cast<nvmlGetUtilFn>(::dlsym(nvml_lib_, "nvmlDeviceGetUtilizationRates"));
            nvml_get_clk_ = reinterpret_cast<nvmlGetClockFn>(::dlsym(nvml_lib_, "nvmlDeviceGetClockInfo"));
            nvml_get_pwr_ = reinterpret_cast<nvmlGetPowerFn>(::dlsym(nvml_lib_, "nvmlDeviceGetPowerUsage"));
            nvml_get_temp_ = reinterpret_cast<nvmlGetTempFn>(::dlsym(nvml_lib_, "nvmlDeviceGetTemperature"));
            nvml_get_fan_ = reinterpret_cast<nvmlGetFanFn>(::dlsym(nvml_lib_, "nvmlDeviceGetFanSpeed"));
            if (!init_fn || init_fn() != 0) {
                ::dlclose(nvml_lib_);
                nvml_lib_ = nullptr;
                return false;
            }
            void* dev = nullptr;
            if (!pci_bus_id.empty() && by_pci) {
                (void)by_pci(pci_bus_id.c_str(), &dev);
            }
            if (!dev && by_idx) {
                (void)by_idx(0u, &dev);
            }
            if (!dev) {
                unload_nvml();
                return false;
            }
            nvml_dev_ = dev;
        }
        if (!nvml_lib_ || !nvml_dev_) return false;
        Snapshot s;
        s.available = true;
        s.source = "nvml";
        if (nvml_get_name_) {
            char buf[96] = {};
            if (nvml_get_name_(nvml_dev_, buf, sizeof(buf) - 1) == 0) s.gpu_name = buf;
        }
        if (nvml_get_util_) {
            NvmlUtil u{};
            if (nvml_get_util_(nvml_dev_, &u) == 0) {
                s.gpu_util_pct = std::clamp(double(u.gpu), 0.0, 100.0);
                s.mem_util_pct = std::clamp(double(u.memory), 0.0, 100.0);
            }
        }
        if (nvml_get_clk_) {
            unsigned int mhz = 0;
            if (nvml_get_clk_(nvml_dev_, 1 /*NVML_CLOCK_SM*/, &mhz) == 0) s.sclk_mhz = static_cast<int>(mhz);
            if (nvml_get_clk_(nvml_dev_, 2 /*NVML_CLOCK_MEM*/, &mhz) == 0) s.mclk_mhz = static_cast<int>(mhz);
        }
        if (nvml_get_pwr_) {
            unsigned int mw = 0;
            if (nvml_get_pwr_(nvml_dev_, &mw) == 0) s.power_w = double(mw) / 1000.0;
        }
        if (nvml_get_temp_) {
            unsigned int tc = 0;
            if (nvml_get_temp_(nvml_dev_, 0 /*NVML_TEMPERATURE_GPU*/, &tc) == 0) {
                s.temp_edge_c = double(tc);
            }
        }
        if (nvml_get_fan_) {
            unsigned int fp = 0;
            if (nvml_get_fan_(nvml_dev_, &fp) == 0) s.fan_pct = std::clamp(double(fp), 0.0, 100.0);
        }
        s.sample_age_ms = 0;
        out = std::move(s);
        return true;
#endif
    }

    mutable std::mutex cfg_mtx_;
    std::string explicit_bridge_file_;
    std::string living_core_dir_;
    std::string pci_bus_id_;
    bool sysfs_resolved_ = false;
    std::string sysfs_device_dir_;
    std::string sysfs_hwmon_dir_;

    mutable std::mutex duty_mtx_;
    mutable std::deque<std::pair<int64_t, int64_t>> duty_intervals_;
    bool duty_active_ = false;
    int64_t duty_start_ms_ = 0;

    mutable std::mutex snap_mtx_;
    Snapshot latest_;

    std::mutex run_mtx_;
    std::condition_variable run_cv_;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;

#if defined(__linux__)
    std::mutex nvml_mtx_;
    bool nvml_tried_ = false;
    void* nvml_lib_ = nullptr;
    void* nvml_dev_ = nullptr;
    nvmlShutdownFn nvml_shutdown_ = nullptr;
    nvmlGetNameFn nvml_get_name_ = nullptr;
    nvmlGetUtilFn nvml_get_util_ = nullptr;
    nvmlGetClockFn nvml_get_clk_ = nullptr;
    nvmlGetPowerFn nvml_get_pwr_ = nullptr;
    nvmlGetTempFn nvml_get_temp_ = nullptr;
    nvmlGetFanFn nvml_get_fan_ = nullptr;
#endif
};

} // namespace hf
