#pragma once

#include <json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace hf {

struct LivingCoreEngineSnapshot {
    std::string model_id;
    double vram_used_mib = 0.0;
    double vram_total_mib = 0.0;
    int context_seq_len = 0;
    int max_context = 0;
    bool statetier_int8 = false;
    int prefix_live_slots = 0;
    int prefix_max_slots = 0;
    std::string active_lora;
    std::vector<std::string> runtime_loras;
    bool busy = false;
};

struct LivingCoreActionResult {
    int http_status = 200;
    nlohmann::json body;
};

// Zero-bloat, localhost-safe Living Core status aggregator + atomic command queue.
// ZERO fork() / system() / popen() — every action atomically writes validated JSON into
// <dir>/pending_action.json for external Python daemons to pick up safely.
class LivingCoreApi {
public:
    explicit LivingCoreApi(std::string dir = "data/living_core", bool readonly = false)
        : dir_(dir.empty() ? "data/living_core" : std::move(dir)),
          readonly_(readonly) {}

    const std::string& dir() const noexcept { return dir_; }
    bool readonly() const noexcept { return readonly_.load(std::memory_order_acquire); }
    // Strictly one-way latch: false -> true allowed live; true -> false is ALWAYS rejected.
    bool set_readonly(bool ro) noexcept {
        if (!ro) return !readonly_.load(std::memory_order_acquire);
        readonly_.store(true, std::memory_order_release);
        return true;
    }

    static bool has_path_traversal(std::string_view p) noexcept {
        if (p.empty()) return false;
        for (char c : p) {
            if (c == '\0' || static_cast<unsigned char>(c) < 0x20) return true;
        }
        if (p.find("..") != std::string_view::npos) {
            // Reject any ".." segment cleanly.
            size_t pos = 0;
            while ((pos = p.find("..", pos)) != std::string_view::npos) {
                const bool left_sep = (pos == 0 || p[pos - 1] == '/' || p[pos - 1] == '\\');
                const bool right_sep = (pos + 2 == p.size() || p[pos + 2] == '/' || p[pos + 2] == '\\');
                if (left_sep && right_sep) return true;
                pos += 2;
            }
        }
        return false;
    }

    static bool is_safe_ident(std::string_view s, size_t max_len = 64) noexcept {
        if (s.empty() || s.size() > max_len) return false;
        if (s.find("..") != std::string_view::npos) return false;
        for (char c : s) {
            const unsigned char u = static_cast<unsigned char>(c);
            const bool ok = std::isalnum(u) || c == '_' || c == '-' || c == '.' || c == '+';
            if (!ok) return false;
        }
        return true;
    }

    nlohmann::json build_status_json(const LivingCoreEngineSnapshot& snap) const {
        const std::filesystem::path base(dir_);
        const std::filesystem::path memcard_path = base.parent_path() / "memcards" / "memcard_status.json";

        bool has_training = false;
        bool has_staging = false;
        bool has_canary = false;
        bool has_history = false;
        bool has_memcard = false;
        bool has_pending = false;

        const nlohmann::json training = read_json_graceful(base / "training_live_status.json", has_training);
        const nlohmann::json staging  = read_json_graceful(base / "staging_status.json", has_staging);
        const nlohmann::json canary   = read_json_graceful(base / "canary_report.json", has_canary);
        const nlohmann::json history  = read_json_graceful(base / "cycle_history.json", has_history);
        const nlohmann::json memcard  = read_json_graceful(memcard_path, has_memcard);
        const nlohmann::json pending  = read_json_graceful(base / "pending_action.json", has_pending);

        return {
            {"ok", true},
            {"living_core_dir", dir_},
            {"readonly", readonly_.load(std::memory_order_acquire)},
            {"files_present", {
                {"training_live_status", has_training},
                {"staging_status", has_staging},
                {"canary_report", has_canary},
                {"cycle_history", has_history},
                {"memcard_status", has_memcard},
                {"pending_action", has_pending}
            }},
            {"training_live_status", training},
            {"staging_status", staging},
            {"canary_report", canary},
            {"cycle_history", history},
            {"memcard_status", memcard},
            {"pending_action", pending},
            {"engine", {
                {"model_id", snap.model_id},
                {"busy", snap.busy},
                {"vram_used_mib", std::round(snap.vram_used_mib * 10.0) / 10.0},
                {"vram_total_mib", std::round(snap.vram_total_mib * 10.0) / 10.0},
                {"context_seq_len", snap.context_seq_len},
                {"max_context", snap.max_context},
                {"statetier_int8", snap.statetier_int8},
                {"prefix_live_slots", snap.prefix_live_slots},
                {"prefix_max_slots", snap.prefix_max_slots},
                {"active_lora", snap.active_lora},
                {"runtime_loras", snap.runtime_loras}
            }}
        };
    }

    LivingCoreActionResult handle_action_raw(const std::string& route_name,
                                             const std::string& raw_body) const {
        if (readonly_.load(std::memory_order_acquire)) {
            return {403, {
                {"ok", false},
                {"error", "Living Core is running in read-only mode (--living-core-readonly)"}
            }};
        }
        if (has_path_traversal(dir_)) {
            return {400, {
                {"ok", false},
                {"error", "Invalid living_core_dir path"}
            }};
        }
        nlohmann::json body = nlohmann::json::object();
        if (!raw_body.empty()) {
            try {
                body = nlohmann::json::parse(raw_body);
            } catch (const std::exception& e) {
                return {400, {{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}};
            }
        }
        if (!body.is_object()) {
            return {400, {{"ok", false}, {"error", "Expected JSON object payload"}}};
        }
        return handle_action(route_name, body);
    }

    LivingCoreActionResult handle_action(const std::string& route_name,
                                         const nlohmann::json& payload) const {
        if (readonly_.load(std::memory_order_acquire)) {
            return {403, {
                {"ok", false},
                {"error", "Living Core is running in read-only mode (--living-core-readonly)"}
            }};
        }
        if (has_path_traversal(dir_)) {
            return {400, {
                {"ok", false},
                {"error", "Invalid living_core_dir path"}
            }};
        }
        if (!payload.is_object()) {
            return {400, {{"ok", false}, {"error", "Expected JSON object payload"}}};
        }

        nlohmann::json validated;
        std::string err;
        if (route_name == "harvest") {
            if (!validate_harvest(payload, validated, err)) return bad_req(err);
        } else if (route_name == "train-start") {
            if (!validate_train_start(payload, validated, err)) return bad_req(err);
        } else if (route_name == "remote-stop") {
            if (!validate_remote_stop(payload, validated, err)) return bad_req(err);
        } else if (route_name == "prepare-bundle") {
            if (!validate_prepare_bundle(payload, validated, err)) return bad_req(err);
        } else if (route_name == "rollback") {
            if (!validate_rollback(payload, validated, err)) return bad_req(err);
        } else {
            return {404, {{"ok", false}, {"error", "Unknown Living Core action: " + route_name}}};
        }

        const int64_t ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const uint64_t seq = ++action_seq_;
        char id_buf[64];
        std::snprintf(id_buf, sizeof(id_buf), "lc_%lld_%llu",
                      static_cast<long long>(ts_ms),
                      static_cast<unsigned long long>(seq));
        const std::string action_id(id_buf);

        nlohmann::json record = {
            {"action_id", action_id},
            {"action", route_name},
            {"ts_ms", ts_ms},
            {"status", "queued"},
            {"payload", validated}
        };

        std::filesystem::path pending_path = std::filesystem::path(dir_) / "pending_action.json";
        if (!write_atomic_json(pending_path, record, err)) {
            return {500, {{"ok", false}, {"error", "Failed to write pending_action.json: " + err}}};
        }

        return {200, {
            {"ok", true},
            {"queued", true},
            {"action", route_name},
            {"action_id", action_id},
            {"pending_file", pending_path.generic_string()},
            {"payload", validated}
        }};
    }

private:
    static LivingCoreActionResult bad_req(const std::string& msg) {
        return {400, {{"ok", false}, {"error", msg}}};
    }

    static nlohmann::json read_json_graceful(const std::filesystem::path& path, bool& present) {
        present = false;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec) {
            return nlohmann::json(nullptr);
        }
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return nlohmann::json(nullptr);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string raw = oss.str();
        if (raw.empty()) return nlohmann::json(nullptr);
        nlohmann::json parsed = nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
        if (parsed.is_discarded()) return nlohmann::json(nullptr);
        present = true;
        return parsed;
    }

    static bool validate_harvest(const nlohmann::json& in, nlohmann::json& out, std::string& err) {
        if (!in.contains("action") || !in["action"].is_string()) {
            err = "harvest requires string 'action' (start|pause|stop)";
            return false;
        }
        const std::string act = in["action"].get<std::string>();
        if (act != "start" && act != "pause" && act != "stop") {
            err = "harvest 'action' must be one of: start, pause, stop";
            return false;
        }
        int max_minutes = 90;
        if (in.contains("max_minutes")) {
            if (!in["max_minutes"].is_number_integer()) {
                err = "harvest 'max_minutes' must be an integer in [1, 240]";
                return false;
            }
            max_minutes = in["max_minutes"].get<int>();
            if (max_minutes < 1 || max_minutes > 240) {
                err = "harvest 'max_minutes' must be in [1, 240]";
                return false;
            }
        }
        bool only_when_idle = true;
        if (in.contains("only_when_idle")) {
            if (!in["only_when_idle"].is_boolean()) {
                err = "harvest 'only_when_idle' must be a boolean";
                return false;
            }
            only_when_idle = in["only_when_idle"].get<bool>();
        }
        out = {
            {"action", act},
            {"max_minutes", max_minutes},
            {"only_when_idle", only_when_idle}
        };
        return true;
    }

    static bool validate_train_start(const nlohmann::json& in, nlohmann::json& out, std::string& err) {
        if (!in.contains("backend") || !in["backend"].is_string()) {
            err = "train-start requires string 'backend' (local_rx7900xtx|colab_g4|ssh_remote)";
            return false;
        }
        const std::string backend = in["backend"].get<std::string>();
        if (backend != "local_rx7900xtx" && backend != "colab_g4" && backend != "ssh_remote") {
            err = "train-start 'backend' must be one of: local_rx7900xtx, colab_g4, ssh_remote";
            return false;
        }
        if (!in.contains("job_type") || !in["job_type"].is_string()) {
            err = "train-start requires string 'job_type'";
            return false;
        }
        const std::string job_type = in["job_type"].get<std::string>();
        if (!is_safe_ident(job_type, 64)) {
            err = "train-start 'job_type' contains invalid characters";
            return false;
        }
        double max_cu_cap = 40.0;
        if (in.contains("max_cu_cap")) {
            if (!in["max_cu_cap"].is_number()) {
                err = "train-start 'max_cu_cap' must be a number in [0, 1000]";
                return false;
            }
            max_cu_cap = in["max_cu_cap"].get<double>();
            if (!std::isfinite(max_cu_cap) || max_cu_cap < 0.0 || max_cu_cap > 1000.0) {
                err = "train-start 'max_cu_cap' must be in [0, 1000]";
                return false;
            }
        }
        bool auto_stop = true;
        if (in.contains("auto_stop_on_finish")) {
            if (!in["auto_stop_on_finish"].is_boolean()) {
                err = "train-start 'auto_stop_on_finish' must be a boolean";
                return false;
            }
            auto_stop = in["auto_stop_on_finish"].get<bool>();
        }
        bool auto_import = true;
        if (in.contains("auto_import_canary")) {
            if (!in["auto_import_canary"].is_boolean()) {
                err = "train-start 'auto_import_canary' must be a boolean";
                return false;
            }
            auto_import = in["auto_import_canary"].get<bool>();
        }
        out = {
            {"backend", backend},
            {"job_type", job_type},
            {"max_cu_cap", max_cu_cap},
            {"auto_stop_on_finish", auto_stop},
            {"auto_import_canary", auto_import}
        };
        return true;
    }

    static bool validate_remote_stop(const nlohmann::json& in, nlohmann::json& out, std::string& err) {
        if (!in.contains("provider") || !in["provider"].is_string()) {
            err = "remote-stop requires string 'provider' (colab_g4|ssh_remote)";
            return false;
        }
        const std::string provider = in["provider"].get<std::string>();
        if (provider != "colab_g4" && provider != "ssh_remote") {
            err = "remote-stop 'provider' must be one of: colab_g4, ssh_remote";
            return false;
        }
        out = {{"provider", provider}};
        return true;
    }

    static bool validate_prepare_bundle(const nlohmann::json& in, nlohmann::json& out, std::string& err) {
        if (!in.contains("target") || !in["target"].is_string()) {
            err = "prepare-bundle requires string 'target' (local|remote)";
            return false;
        }
        const std::string target = in["target"].get<std::string>();
        if (target != "local" && target != "remote") {
            err = "prepare-bundle 'target' must be one of: local, remote";
            return false;
        }
        out = {{"target", target}};
        return true;
    }

    static bool validate_rollback(const nlohmann::json& in, nlohmann::json& out, std::string& err) {
        if (!in.contains("slot") || !in["slot"].is_number_integer()) {
            err = "rollback requires integer 'slot' (1 or 2)";
            return false;
        }
        const int slot = in["slot"].get<int>();
        if (slot != 1 && slot != 2) {
            err = "rollback 'slot' must be 1 or 2";
            return false;
        }
        if (!in.contains("target_version") || !in["target_version"].is_string()) {
            err = "rollback requires string 'target_version'";
            return false;
        }
        const std::string tv = in["target_version"].get<std::string>();
        if (!is_safe_ident(tv, 64)) {
            err = "rollback 'target_version' contains invalid characters or path traversal";
            return false;
        }
        out = {{"slot", slot}, {"target_version", tv}};
        return true;
    }

    bool write_atomic_json(const std::filesystem::path& target,
                           const nlohmann::json& data,
                           std::string& err) const {
        std::lock_guard<std::mutex> lk(write_mtx_);
        std::error_code ec;
        const auto parent = target.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, ec);
            if (ec) {
                err = "create_directories failed: " + ec.message();
                return false;
            }
        }
        const std::string tmp_name = target.filename().string() + ".tmp." + std::to_string(++tmp_seq_);
        const std::filesystem::path tmp_path = parent / tmp_name;
        const std::string serialized = data.dump(2) + "\n";

        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                err = "unable to open temp file for writing";
                return false;
            }
            ofs.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
            ofs.flush();
            if (!ofs.good()) {
                err = "failed writing temp file";
                ofs.close();
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }

        std::filesystem::rename(tmp_path, target, ec);
        if (ec) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            err = "atomic rename failed: " + ec.message();
            return false;
        }
        return true;
    }

    std::string dir_;
    std::atomic<bool> readonly_{false};
    mutable std::mutex write_mtx_;
    mutable std::atomic<uint64_t> action_seq_{0};
    mutable std::atomic<uint64_t> tmp_seq_{0};
};

} // namespace hf
