#include "prefix_disk_spill.hpp"
#include "env_compat.hpp"
#include "json.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include "win_compat.hpp"
#else
#include <sys/file.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_set>
#include <utility>

namespace fs = std::filesystem;

#if defined(_WIN32)
#define close _close
#define read  _read
#define write _write
#define unlink _unlink
#define fstat _fstat64
#define stat  _stat64

static int win_rename(const char* from, const char* to) {
    return ::MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
}
#define rename win_rename

static int win_pread(int fd, void* buf, size_t len, long long off) {
    if (_lseeki64(fd, off, SEEK_SET) < 0) return -1;
    return _read(fd, buf, static_cast<unsigned>(std::min<size_t>(len, 1u << 30)));
}
#define pread win_pread
#endif

namespace hf {

namespace {

int64_t now_unix_sec() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

int spill_open(const std::string& path, int flags, int mode = 0) {
#if defined(_WIN32)
    return _open(path.c_str(), flags | _O_BINARY, mode);
#else
    return ::open(path.c_str(), flags, mode);
#endif
}

std::string hex128(Hash128 h) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf);
}

bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        int64_t n;
#if defined(_WIN32)
        n = ::write(fd, p + done, static_cast<unsigned>(std::min<size_t>(len - done, 1u << 30)));
#else
        n = ::write(fd, p + done, len - done);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pread_all_fd(int fd, void* buf, size_t len, int64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        auto n = ::pread(fd, p + done, len - done, off + static_cast<int64_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static std::atomic<uint64_t> g_tmp_ctr{0};

unsigned long current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long>(::_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t avalanche64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

bool fsync_fd_all(int fd) {
#if defined(_WIN32)
    return ::_commit(fd) == 0;
#else
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return true;
#endif
}

bool fsync_parent_dir(const std::string& path, std::string* err_out = nullptr) {
#if !defined(_WIN32)
    const fs::path parent = fs::path(path).parent_path();
    if (parent.empty()) return true;
    int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) {
        const int err = errno;
        std::fprintf(stderr, "[PrefixSpill] Warning: failed to open parent dir %s for fsync: %s\n",
                     parent.c_str(), std::strerror(err));
        if (err_out) *err_out = "open parent dir " + parent.string() + ": " + std::strerror(err);
        return false;
    }
    bool ok = true;
    while (::fsync(dfd) != 0) {
        if (errno == EINTR) continue;
        const int err = errno;
        std::fprintf(stderr, "[PrefixSpill] Warning: fsync failed on parent dir %s: %s\n",
                     parent.c_str(), std::strerror(err));
        if (err_out) *err_out = "fsync parent dir " + parent.string() + ": " + std::strerror(err);
        ok = false;
        break;
    }
    if (::close(dfd) != 0) {
        const int err = errno;
        std::fprintf(stderr, "[PrefixSpill] Warning: close failed on parent dir %s: %s\n",
                     parent.c_str(), std::strerror(err));
        if (ok && err_out) *err_out = "close parent dir " + parent.string() + ": " + std::strerror(err);
        ok = false;
    }
    return ok;
#else
    (void)path;
    (void)err_out;
    return true;
#endif
}

bool unlink_spill_file(const std::string& path) {
    if (::unlink(path.c_str()) == 0) return true;
    if (errno == ENOENT) return true;
    std::fprintf(stderr, "[PrefixSpill] Warning: failed to unlink %s: %s\n",
                 path.c_str(), std::strerror(errno));
    return false;
}

bool is_temp_spill_file(const fs::path& p) {
    const std::string name = p.filename().string();
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) return true;
    return name.find(".tmp.") != std::string::npos;
}

bool is_16_hex_dirname(const std::string& name) noexcept {
    if (name.size() != 16) return false;
    for (char c : name) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

bool has_suffix(const std::string& s, const char* suffix) noexcept {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

size_t resolve_max_pending_bytes() noexcept {
    const char* v = hf::env::get("NEFON_PREFIX_DISK_QUEUE_MIB");
    if (!v || v[0] == '\0') return PrefixDiskSpill::DEFAULT_MAX_PENDING_BYTES;
    char* end = nullptr;
    const long long mib = std::strtoll(v, &end, 10);
    if (end == v || mib < 0) return PrefixDiskSpill::DEFAULT_MAX_PENDING_BYTES;
    if (mib == 0) return 0; // sentinel: legacy 6-entry cap
    return static_cast<size_t>(std::min<long long>(mib, 8192)) << 20;
}

void dedup_hashes(std::vector<Hash128>& v) {
    if (v.size() <= 1) return;
    std::sort(v.begin(), v.end(), [](const Hash128& a, const Hash128& b) {
        return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
    });
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

struct SiblingLockGuard {
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool locked = false;

    SiblingLockGuard() = default;
    SiblingLockGuard(const SiblingLockGuard&) = delete;
    SiblingLockGuard& operator=(const SiblingLockGuard&) = delete;

    bool try_lock_if_exists(const std::string& lock_path) {
        if (lock_path.empty()) return true;
#if defined(_WIN32)
        h = ::CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return true;
        OVERLAPPED ov{};
        if (!::LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
            ::CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
            return false;
        }
        locked = true;
        return true;
#else
        std::error_code ec;
        if (!fs::exists(lock_path, ec) || ec) return true;
        fd = ::open(lock_path.c_str(), O_RDWR);
        if (fd < 0) return true;
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        locked = true;
        return true;
#endif
    }

    ~SiblingLockGuard() {
#if defined(_WIN32)
        if (h != INVALID_HANDLE_VALUE) {
            if (locked) {
                OVERLAPPED ov{};
                (void)::UnlockFileEx(h, 0, 1, 0, &ov);
            }
            ::CloseHandle(h);
        }
#else
        if (fd >= 0) {
            if (locked) (void)::flock(fd, LOCK_UN);
            ::close(fd);
        }
#endif
    }
};

struct WriteFileResult {
    bool committed = false;
    bool dir_synced = false;
    std::string error;
};

WriteFileResult atomic_write_file(const std::string& final_path,
                                  const void* hdr, size_t hdr_bytes,
                                  const void* payload, size_t payload_bytes,
                                  bool force_sync = false) {
    WriteFileResult res;
    const uint64_t seq = g_tmp_ctr.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = final_path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq);
    int fd = spill_open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        const int err = errno;
        res.error = "open " + tmp_path + ": " + std::strerror(err);
        return res;
    }
    bool ok = true;
    if (hdr && hdr_bytes > 0) {
        ok = write_all_fd(fd, hdr, hdr_bytes);
        if (!ok) res.error = "write header " + tmp_path + ": " + std::strerror(errno);
    }
    if (ok && payload && payload_bytes > 0) {
        ok = write_all_fd(fd, payload, payload_bytes);
        if (!ok) res.error = "write payload " + tmp_path + ": " + std::strerror(errno);
    }
#if !defined(__linux__)
    (void)force_sync;
    if (ok) {
        ok = fsync_fd_all(fd);
        if (!ok) res.error = "fsync " + tmp_path + ": " + std::strerror(errno);
    }
#else
    if (ok && force_sync) {
        ok = fsync_fd_all(fd);
        if (!ok) res.error = "fsync " + tmp_path + ": " + std::strerror(errno);
    }
#endif
    if (::close(fd) != 0) {
        const int err = errno;
        if (ok) res.error = "close " + tmp_path + ": " + std::strerror(err);
        ok = false;
    }
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return res;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        const int err = errno;
        res.error = "rename " + tmp_path + " -> " + final_path + ": " + std::strerror(err);
        ::unlink(tmp_path.c_str());
        return res;
    }
    res.committed = true;
#if defined(__linux__)
    // Patch 0006: no fsync per bulk spill file; checksum rejects torn files after power loss,
    // and writer_loop() issues one syncfs() when the queue drains. Control files pass force_sync=true.
    if (force_sync) {
        std::string dir_err;
        res.dir_synced = fsync_parent_dir(final_path, &dir_err);
        if (!res.dir_synced) res.error = std::move(dir_err);
    } else {
        res.dir_synced = true;
    }
#else
    std::string dir_err;
    res.dir_synced = fsync_parent_dir(final_path, &dir_err);
    if (!res.dir_synced) {
        res.error = std::move(dir_err);
    }
#endif
    return res;
}

} // namespace

uint64_t PrefixDiskSpill::compute_payload_checksum(const void* data, size_t bytes) noexcept {
    static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static constexpr uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    static constexpr uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    static constexpr uint64_t P5 = 0x27D4EB2F165667C5ULL;

    static_assert(sizeof(DiskKvHeader) == 136, "DiskKvHeader layout changed");
    static_assert(offsetof(DiskKvHeader, flags) == 44, "DiskKvHeader::flags offset changed");
    static_assert(offsetof(DiskKvHeader, payload_bytes) == 112, "DiskKvHeader::payload_bytes offset changed");
    static_assert(offsetof(DiskKvHeader, payload_checksum) == 120, "DiskKvHeader::payload_checksum offset changed");
    static_assert(offsetof(DiskKvHeader, model_fp) == 128, "DiskKvHeader::model_fp offset changed");
    static_assert(sizeof(DiskStateHeader) == 1128, "DiskStateHeader layout changed");
    static_assert(offsetof(DiskStateHeader, flags) == 56, "DiskStateHeader::flags offset changed");
    static_assert(offsetof(DiskStateHeader, payload_bytes) == 80, "DiskStateHeader::payload_bytes offset changed");
    static_assert(offsetof(DiskStateHeader, payload_checksum) == 88, "DiskStateHeader::payload_checksum offset changed");
    static_assert(offsetof(DiskStateHeader, model_fp) == 96, "DiskStateHeader::model_fp offset changed");
    static_assert(offsetof(DiskStateHeader, tiles) == 104, "DiskStateHeader::tiles offset changed");

    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = bytes;
    uint64_t h = 0;

    if (p && rem >= 32) {
        uint64_t v1 = P1 + P2;
        uint64_t v2 = P2;
        uint64_t v3 = 0;
        uint64_t v4 = 0ULL - P1;
        while (rem >= 32) {
            v1 = rotl64(v1 + load_le64(p + 0) * P2, 31) * P1;
            v2 = rotl64(v2 + load_le64(p + 8) * P2, 31) * P1;
            v3 = rotl64(v3 + load_le64(p + 16) * P2, 31) * P1;
            v4 = rotl64(v4 + load_le64(p + 24) * P2, 31) * P1;
            p += 32;
            rem -= 32;
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = (h ^ (rotl64(v1 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (rotl64(v2 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (rotl64(v3 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (rotl64(v4 * P2, 31) * P1)) * P1 + P4;
    } else {
        h = P5;
    }

    h += static_cast<uint64_t>(bytes);
    if (p) {
        while (rem >= 8) {
            const uint64_t k1 = rotl64(load_le64(p) * P2, 31) * P1;
            h = rotl64(h ^ k1, 27) * P1 + P4;
            p += 8;
            rem -= 8;
        }
        while (rem > 0) {
            h = rotl64(h ^ (static_cast<uint64_t>(*p++) * P5), 11) * P1;
            --rem;
        }
    }
    return avalanche64(h);
}

PrefixDiskSpill::~PrefixDiskSpill() {
    release();
}

void PrefixDiskSpill::release_lock() noexcept {
#if defined(_WIN32)
    if (lock_handle_) {
        HANDLE h = static_cast<HANDLE>(lock_handle_);
        OVERLAPPED ov{};
        (void)::UnlockFileEx(h, 0, 1, 0, &ov);
        (void)::CloseHandle(h);
        lock_handle_ = nullptr;
    }
    lock_fd_ = -1;
#else
    if (lock_fd_ >= 0) {
        (void)::flock(lock_fd_, LOCK_UN);
        (void)::close(lock_fd_);
        lock_fd_ = -1;
    }
    lock_handle_ = nullptr;
#endif
}

std::string PrefixDiskSpill::kv_path(Hash128 h) const {
    return kv_dir_ + "/" + hex128(h) + ".kv";
}

std::string PrefixDiskSpill::state_path(Hash128 h) const {
    return st_dir_ + "/" + hex128(h) + ".st";
}

std::string PrefixDiskSpill::gdn_path(Hash128 root_h, int pos) const {
    return gdn_dir_ + "/" + hex128(root_h) + "_" + std::to_string(pos) + ".f16";
}

std::string PrefixDiskSpill::session_path(Hash128 leaf) const {
    return sessions_dir_ + "/" + hex128(leaf) + ".sess";
}

std::string PrefixDiskSpill::settings_path() const {
    return dir_ + "/settings.json";
}

bool PrefixDiskSpill::load_settings_limit(uint64_t& out_limit_bytes) const {
    out_limit_bytes = 0;
    std::ifstream ifs(settings_path());
    if (!ifs) return false;
    try {
        nlohmann::json j = nlohmann::json::parse(ifs);
        if (!j.is_object()) return false;
        if (j.contains("limit_bytes") && j["limit_bytes"].is_number_unsigned()) {
            const uint64_t v = j["limit_bytes"].get<uint64_t>();
            if (v > 0) {
                out_limit_bytes = v;
                return true;
            }
        }
        if (j.contains("spill_limit_gib") && j["spill_limit_gib"].is_number()) {
            const double gib = j["spill_limit_gib"].get<double>();
            if (gib > 0.0) {
                out_limit_bytes = static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0);
                return out_limit_bytes > 0;
            }
        }
    } catch (...) {
        return false;
    }
    return false;
}

bool PrefixDiskSpill::save_settings_limit(uint64_t limit_bytes) const {
    nlohmann::json j = {
        {"limit_bytes", limit_bytes},
        {"spill_limit_gib", static_cast<double>(limit_bytes) / static_cast<double>(1ULL << 30)},
        {"updated_unix", now_unix_sec()}
    };
    const std::string s = j.dump(2) + "\n";
    const WriteFileResult wres = atomic_write_file(settings_path(), nullptr, 0, s.data(), s.size(), /*force_sync=*/true);
    return wres.committed;
}

bool PrefixDiskSpill::init(const std::string& dir, size_t max_bytes,
                           size_t kv_payload_bytes, size_t state_payload_bytes,
                           uint32_t kv_layout_tag, uint64_t model_fp, bool scan_siblings) {
    release();
    if (dir.empty() || max_bytes < (kv_payload_bytes + state_payload_bytes) * 2) {
        return false;
    }
    try {
        fs::create_directories(dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[PrefixSpill] Failed to create dir %s: %s\n", dir.c_str(), e.what());
        return false;
    }

    const std::string lock_path = dir + "/.lock";
#if defined(_WIN32)
    HANDLE lh = ::CreateFileA(
        lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
        OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (lh == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[PrefixSpill] Failed to open lock file %s (err=%lu); disabling disk spill\n",
                     lock_path.c_str(), static_cast<unsigned long>(::GetLastError()));
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    OVERLAPPED ov{};
    if (!::LockFileEx(lh, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
        const unsigned long err = static_cast<unsigned long>(::GetLastError());
        ::CloseHandle(lh);
        std::fprintf(stderr,
                     "[PrefixSpill] Spill directory %s is locked by another process (err=%lu); disabling disk spill\n",
                     dir.c_str(), err);
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    lock_handle_ = lh;
#else
    int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lfd < 0) {
        std::fprintf(stderr, "[PrefixSpill] Failed to open lock file %s: %s; disabling disk spill\n",
                     lock_path.c_str(), std::strerror(errno));
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        const int err = errno;
        ::close(lfd);
        std::fprintf(stderr,
                     "[PrefixSpill] Spill directory %s is locked by another process (%s); disabling disk spill\n",
                     dir.c_str(), std::strerror(err));
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    lock_fd_ = lfd;
#endif

    kv_layout_tag_ = kv_layout_tag & KV_LAYOUT_MASK;
    model_fp_ = model_fp;
    try {
        kv_dir_       = dir + "/kv";
        st_dir_       = dir + "/st";
        gdn_dir_      = dir + "/gdn";
        sessions_dir_ = dir + "/sessions";
        fs::create_directories(kv_dir_);
        fs::create_directories(st_dir_);
        fs::create_directories(gdn_dir_);
        fs::create_directories(sessions_dir_);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[PrefixSpill] Failed to create subdirs under %s: %s\n", dir.c_str(), e.what());
        release_lock();
        model_fp_ = 0;
        enabled_.store(false, std::memory_order_release);
        return false;
    }

    dir_ = dir;
    scan_siblings_ = scan_siblings;
    max_bytes_ = max_bytes;
    uint64_t persisted_limit = 0;
    if (load_settings_limit(persisted_limit) && persisted_limit > 0) {
        // UI/settings.json value overrides CLI --prefix-spill-gib on restart.
        max_bytes_ = static_cast<size_t>(persisted_limit);
    }
    max_bytes_atomic_.store(static_cast<uint64_t>(max_bytes_), std::memory_order_relaxed);
    kv_payload_bytes_ = kv_payload_bytes;
    state_payload_bytes_ = state_payload_bytes;
    max_pending_bytes_ = resolve_max_pending_bytes();
    stop_ = false;
    flush_requested_ = false;
    enqueuer_waiting_ = 0;
    writes_deferred_.store(false, std::memory_order_relaxed);
    write_errors_.store(0, std::memory_order_relaxed);
    last_write_failed_.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        last_error_.clear();
        foreign_files_.clear();
        foreign_kv_idx_.clear();
        foreign_st_idx_.clear();
        foreign_bytes_ = 0;
        kv_refs_.clear();
        st_refs_.clear();
        sessions_.clear();
        pending_bytes_ = 0;
        errors_at_last_flush_ = 0;
        epoch_ = 0;
        protect_epoch_ = 0;
    }

    scan_existing();
    writer_ = std::thread(&PrefixDiskSpill::writer_loop, this);
    enabled_.store(true, std::memory_order_release);

    std::fprintf(stderr,
                 "[PrefixSpill] L3 NVMe spillover ready at %s (fp=%016llx, budget=%.1f GiB, loaded %zu KV + %zu state + %zu sessions, %.2f GiB on disk)\n",
                 dir_.c_str(),
                 static_cast<unsigned long long>(model_fp_),
                 static_cast<double>(max_bytes_) / static_cast<double>(1ULL << 30),
                 kv_index_.size(), st_index_.size(), sessions_.size(),
                 static_cast<double>(total_bytes_.load()) / static_cast<double>(1ULL << 30));
    return true;
}

void PrefixDiskSpill::release() {
    const bool was_enabled = enabled_.exchange(false, std::memory_order_acq_rel);
    if (was_enabled || writer_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            flush_requested_ = true;
            writes_deferred_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        cv_space_.notify_all();
        if (writer_.joinable()) writer_.join();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            pending_.clear();
            pending_bytes_ = 0;
            kv_index_.clear();
            st_index_.clear();
            kv_gen_.clear();
            st_gen_.clear();
            kv_refs_.clear();
            st_refs_.clear();
            sessions_.clear();
            gdn_files_.clear();
            foreign_files_.clear();
            foreign_kv_idx_.clear();
            foreign_st_idx_.clear();
            foreign_bytes_ = 0;
            errors_at_last_flush_ = 0;
            enqueuer_waiting_ = 0;
            epoch_ = 0;
            protect_epoch_ = 0;
            total_bytes_.store(0);
            last_write_failed_.store(false, std::memory_order_relaxed);
            last_error_.clear();
        }
    }
    model_fp_ = 0;
    release_lock();
}

void PrefixDiskSpill::set_writes_deferred(bool deferred) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        writes_deferred_.store(deferred, std::memory_order_release);
    }
    if (!deferred) {
        cv_.notify_all();
    }
}

bool PrefixDiskSpill::flush() {
    if (!enabled()) return false;
    std::unique_lock<std::mutex> lk(mtx_);
    flush_requested_ = true;
    cv_.notify_all();
    cv_done_.wait(lk, [&]() { return stop_ || (pending_.empty() && !writer_busy_); });
    flush_requested_ = false;
    const uint64_t cur_errs = write_errors_.load(std::memory_order_relaxed);
    const bool ok = !stop_ && (cur_errs == errors_at_last_flush_);
    errors_at_last_flush_ = cur_errs;
    return ok;
}

std::string PrefixDiskSpill::last_error() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return last_error_;
}

void PrefixDiskSpill::clear() {
    if (!enabled()) return;
    flush();
    std::vector<UnlinkItem> manifests;
    std::vector<UnlinkItem> files;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = sessions_.begin(); it != sessions_.end(); ) {
            if (!it->second.is_foreign) {
                sub_session_refs_locked(it->second);
                manifests.push_back(UnlinkItem{it->second.manifest_path, {}, 0, true, false, false, it->first, {}, {}, 0});
                it = sessions_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = kv_index_.begin(); it != kv_index_.end(); ) {
            files.push_back(UnlinkItem{kv_path(it->first), {}, it->second.file_bytes, false, false, false, it->first, it->second, {}, 0});
            const uint64_t sz = it->second.file_bytes;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = kv_index_.erase(it);
        }
        for (auto it = st_index_.begin(); it != st_index_.end(); ) {
            files.push_back(UnlinkItem{state_path(it->first), {}, it->second.file_bytes, false, false, true, it->first, {}, it->second, 0});
            const uint64_t sz = it->second.file_bytes;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = st_index_.erase(it);
        }
        for (auto it = gdn_files_.begin(); it != gdn_files_.end(); ) {
            files.push_back(UnlinkItem{it->first, {}, it->second, false, false, false, {}, {}, {}, 0});
            const uint64_t sz = it->second;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = gdn_files_.erase(it);
        }
        total_bytes_.store(foreign_bytes_, std::memory_order_relaxed);
    }
    execute_unlinks(manifests, files);
}

void PrefixDiskSpill::add_session_refs_locked(const SessionRecord& s) {
    for (const Hash128& h : s.blocks) {
        ++kv_refs_[h];
    }
    for (const Hash128& h : s.states) {
        ++st_refs_[h];
    }
}

void PrefixDiskSpill::sub_session_refs_locked(const SessionRecord& s) {
    for (const Hash128& h : s.blocks) {
        auto it = kv_refs_.find(h);
        if (it != kv_refs_.end()) {
            if (it->second <= 1) kv_refs_.erase(it);
            else --it->second;
        }
    }
    for (const Hash128& h : s.states) {
        auto it = st_refs_.find(h);
        if (it != st_refs_.end()) {
            if (it->second <= 1) st_refs_.erase(it);
            else --it->second;
        }
    }
}

bool PrefixDiskSpill::write_session_manifest(const SessionRecord& s) {
    DiskSessionHeader hdr{};
    hdr.magic = SESSION_MAGIC;
    hdr.version = SESSION_VER;
    hdr.leaf_hi = s.leaf.hi;
    hdr.leaf_lo = s.leaf.lo;
    hdr.last_used_unix = s.last_used_unix;
    hdr.model_fp = s.model_fp;
    hdr.kv_layout_tag = s.kv_layout_tag;
    hdr.n_blocks = static_cast<uint32_t>(s.blocks.size());
    hdr.n_states = static_cast<uint32_t>(s.states.size());

    const size_t n_total = s.blocks.size() + s.states.size();
    std::vector<uint64_t> words;
    words.reserve(n_total * 2);
    for (const Hash128& h : s.blocks) { words.push_back(h.hi); words.push_back(h.lo); }
    for (const Hash128& h : s.states) { words.push_back(h.hi); words.push_back(h.lo); }
    const size_t payload_bytes = words.size() * sizeof(uint64_t);
    hdr.payload_checksum = compute_payload_checksum(words.empty() ? nullptr : words.data(), payload_bytes);

    const WriteFileResult wres = atomic_write_file(
        s.manifest_path, &hdr, sizeof(hdr),
        words.empty() ? nullptr : words.data(), payload_bytes,
        /*force_sync=*/false);
    return wres.committed;
}

bool PrefixDiskSpill::record_session(
    Hash128 leaf,
    const std::vector<Hash128>& blocks,
    const std::vector<Hash128>& states,
    int64_t last_used_unix,
    Hash128 supersede_leaf)
{
    if (!enabled() || leaf.is_zero()) return false;
    SessionRecord rec;
    rec.leaf = leaf;
    rec.manifest_path = session_path(leaf);
    rec.last_used_unix = (last_used_unix > 0) ? last_used_unix : now_unix_sec();
    rec.model_fp = model_fp_;
    rec.kv_layout_tag = kv_layout_tag_;
    rec.blocks = blocks;
    rec.states = states;
    rec.is_foreign = false;
    dedup_hashes(rec.blocks);
    dedup_hashes(rec.states);

    std::vector<UnlinkItem> supersede_manifests;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = sessions_.find(leaf);
        if (it != sessions_.end()) {
            rec.in_use = it->second.in_use;
            sub_session_refs_locked(it->second);
            rec.seq = ++next_session_seq_;
            it->second = rec;
        } else {
            rec.seq = ++next_session_seq_;
            sessions_.emplace(leaf, rec);
        }
        add_session_refs_locked(rec);
        ok = write_session_manifest(rec);
        if (!ok) {
            write_errors_.fetch_add(1, std::memory_order_relaxed);
            last_error_ = "failed to write session manifest " + rec.manifest_path;
        } else if (!supersede_leaf.is_zero() && supersede_leaf != leaf &&
                   std::binary_search(rec.blocks.begin(), rec.blocks.end(), supersede_leaf,
                                      [](const Hash128& a, const Hash128& b) {
                                          return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
                                      })) {
            auto sit = sessions_.find(supersede_leaf);
            if (sit != sessions_.end() && !sit->second.is_foreign) {
                if (sit->second.in_use) {
                    auto cur_it = sessions_.find(leaf);
                    if (cur_it != sessions_.end()) cur_it->second.in_use = true;
                }
                supersede_manifests.push_back(UnlinkItem{
                    sit->second.manifest_path, {}, 0, true, false, false, supersede_leaf, {}, {}, 0
                });
                sub_session_refs_locked(sit->second);
                sessions_.erase(sit);
            }
        }
        protect_epoch_ = epoch_;
    }
    if (!supersede_manifests.empty()) {
        execute_unlinks(supersede_manifests, {});
    }
    return ok;
}

bool PrefixDiskSpill::touch_session(Hash128 leaf, int64_t last_used_unix) {
    if (!enabled() || leaf.is_zero()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = sessions_.find(leaf);
    if (it == sessions_.end()) return false;
    const int64_t ts = (last_used_unix > 0) ? last_used_unix : now_unix_sec();
    if (ts >= it->second.last_used_unix) {
        it->second.last_used_unix = ts;
    }
    it->second.seq = ++next_session_seq_;
    if (it->second.is_foreign) return true;
    return write_session_manifest(it->second);
}

void PrefixDiskSpill::set_session_in_use(Hash128 leaf, bool in_use) {
    if (leaf.is_zero()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = sessions_.find(leaf);
    if (it != sessions_.end()) {
        it->second.in_use = in_use;
    }
}

bool PrefixDiskSpill::has_session(Hash128 leaf) const {
    if (!enabled() || leaf.is_zero()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    return sessions_.find(leaf) != sessions_.end();
}

size_t PrefixDiskSpill::num_sessions() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return sessions_.size();
}

void PrefixDiskSpill::scan_sessions_from_dir_locked(
    const std::string& sess_dir,
    const std::string& sib_lock_path)
{
    std::error_code ec;
    if (sess_dir.empty() || !fs::exists(sess_dir, ec) || ec || !fs::is_directory(sess_dir, ec)) return;
    const bool is_sibling = !sib_lock_path.empty();
    for (const auto& ent : fs::directory_iterator(sess_dir, ec)) {
        if (ec || !ent.is_regular_file(ec)) continue;
        const std::string p = ent.path().string();
        if (is_temp_spill_file(ent.path())) {
            if (!is_sibling) (void)unlink_spill_file(p);
            continue;
        }
        if (!has_suffix(ent.path().filename().string(), ".sess")) continue;
        int fd = spill_open(p, O_RDONLY);
        if (fd < 0) continue;
        DiskSessionHeader hdr{};
        struct stat st{};
        const bool hdr_read = (::fstat(fd, &st) == 0) &&
                              pread_all_fd(fd, &hdr, sizeof(hdr), 0);
        if (!hdr_read || hdr.magic != SESSION_MAGIC || hdr.version != SESSION_VER) {
            ::close(fd);
            // Never delete foreign-magic files or newer/unknown session manifest versions.
            continue;
        }
        const uint64_t n_total = uint64_t(hdr.n_blocks) + uint64_t(hdr.n_states);
        const uint64_t payload_bytes = n_total * sizeof(Hash128);
        if (static_cast<uint64_t>(st.st_size) != sizeof(hdr) + payload_bytes ||
            n_total > (1ULL << 20)) {
            ::close(fd);
            if (!is_sibling) (void)unlink_spill_file(p);
            continue;
        }
        std::vector<uint64_t> words(size_t(n_total * 2));
        const bool body_ok = payload_bytes == 0 ||
            pread_all_fd(fd, words.data(), size_t(payload_bytes), static_cast<int64_t>(sizeof(hdr)));
        ::close(fd);
        if (!body_ok || compute_payload_checksum(words.empty() ? nullptr : words.data(), size_t(payload_bytes)) != hdr.payload_checksum) {
            if (!is_sibling) (void)unlink_spill_file(p);
            continue;
        }
        SessionRecord rec;
        rec.leaf = Hash128{hdr.leaf_hi, hdr.leaf_lo};
        rec.manifest_path = p;
        rec.sib_lock_path = sib_lock_path;
        rec.last_used_unix = hdr.last_used_unix;
        rec.seq = ++next_session_seq_;
        rec.model_fp = hdr.model_fp;
        rec.kv_layout_tag = hdr.kv_layout_tag;
        rec.is_foreign = is_sibling || (hdr.model_fp != model_fp_ || hdr.kv_layout_tag != kv_layout_tag_);
        rec.blocks.reserve(hdr.n_blocks);
        for (uint32_t i = 0; i < hdr.n_blocks; ++i) {
            rec.blocks.push_back(Hash128{words[size_t(i) * 2], words[size_t(i) * 2 + 1]});
        }
        rec.states.reserve(hdr.n_states);
        const size_t st_base = size_t(hdr.n_blocks) * 2;
        for (uint32_t i = 0; i < hdr.n_states; ++i) {
            rec.states.push_back(Hash128{words[st_base + size_t(i) * 2], words[st_base + size_t(i) * 2 + 1]});
        }
        dedup_hashes(rec.blocks);
        dedup_hashes(rec.states);
        auto it = sessions_.find(rec.leaf);
        if (it != sessions_.end()) {
            sub_session_refs_locked(it->second);
            it->second = std::move(rec);
            add_session_refs_locked(it->second);
        } else {
            add_session_refs_locked(rec);
            sessions_.emplace(rec.leaf, std::move(rec));
        }
    }
}

void PrefixDiskSpill::scan_sessions_locked() {
    scan_sessions_from_dir_locked(sessions_dir_, std::string{});
}

void PrefixDiskSpill::scan_existing() {
    std::error_code ec;
    uint64_t bytes = 0;

    // Scan KV chunks
    for (const auto& ent : fs::directory_iterator(kv_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (is_temp_spill_file(ent.path())) {
            (void)unlink_spill_file(p);
            continue;
        }
        if (!has_suffix(ent.path().filename().string(), ".kv")) continue;
        int fd = spill_open(p, O_RDONLY);
        if (fd < 0) continue;
        DiskKvHeader hdr{};
        struct stat st{};
        const bool hdr_ok = (::fstat(fd, &st) == 0) &&
                            pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                            hdr.magic == KV_MAGIC &&
                            hdr.version == FORMAT_VER;
        if (!hdr_ok) {
            ::close(fd);
            // Never delete non-MegaSlot files; only unlink corrupt/truncated MegaSlot files.
            continue;
        }
        const uint32_t file_layout = (hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK;
        if (file_layout != kv_layout_tag_ || hdr.model_fp != model_fp_) {
            const uint64_t fsz = static_cast<uint64_t>(st.st_size);
            const int64_t f_mtime = static_cast<int64_t>(st.st_mtime);
            ::close(fd);
            const Hash128 fh{hdr.hash_hi, hdr.hash_lo};
            const size_t idx = foreign_files_.size();
            foreign_files_.push_back(ForeignFile{p, std::string{}, fh, false, fsz, f_mtime});
            foreign_kv_idx_[fh] = idx;
            foreign_bytes_ += fsz;
            bytes += fsz;
            continue;
        }
        const bool ok = hdr.payload_bytes == kv_payload_bytes_ &&
                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + kv_payload_bytes_;
        ::close(fd);
        if (!ok) {
            (void)unlink_spill_file(p);
            continue;
        }
        Hash128 h{hdr.hash_hi, hdr.hash_lo};
        KvDiskMeta m{};
        m.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        m.prefix_tokens = hdr.prefix_tokens;
        std::memcpy(m.exact_mask, hdr.exact_mask, sizeof(m.exact_mask));
        m.has_exact_mask = (hdr.flags & 1u) != 0;
        m.last_epoch = ++epoch_;
        m.file_bytes = static_cast<uint64_t>(st.st_size);
        kv_index_[h] = m;
        kv_gen_[h] = next_gen_++;
        bytes += m.file_bytes;
    }

    // Scan State files
    for (const auto& ent : fs::directory_iterator(st_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (is_temp_spill_file(ent.path())) {
            (void)unlink_spill_file(p);
            continue;
        }
        if (!has_suffix(ent.path().filename().string(), ".st")) continue;
        int fd = spill_open(p, O_RDONLY);
        if (fd < 0) continue;
        DiskStateHeader hdr{};
        struct stat st{};
        const bool hdr_ok = (::fstat(fd, &st) == 0) &&
                            pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                            hdr.magic == STATE_MAGIC &&
                            hdr.version == FORMAT_VER;
        if (!hdr_ok) {
            ::close(fd);
            continue;
        }
        const uint32_t file_layout = (hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK;
        if (file_layout != kv_layout_tag_ || hdr.model_fp != model_fp_) {
            const uint64_t fsz = static_cast<uint64_t>(st.st_size);
            const int64_t f_mtime = static_cast<int64_t>(st.st_mtime);
            ::close(fd);
            const Hash128 fh{hdr.hash_hi, hdr.hash_lo};
            const size_t idx = foreign_files_.size();
            foreign_files_.push_back(ForeignFile{p, std::string{}, fh, true, fsz, f_mtime});
            foreign_st_idx_[fh] = idx;
            foreign_bytes_ += fsz;
            bytes += fsz;
            continue;
        }
        const bool ok = hdr.payload_bytes == state_payload_bytes_ &&
                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + state_payload_bytes_;
        ::close(fd);
        if (!ok) {
            (void)unlink_spill_file(p);
            continue;
        }
        Hash128 h{hdr.hash_hi, hdr.hash_lo};
        StateDiskMeta m{};
        m.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        m.prefix_tokens = hdr.prefix_tokens;
        m.comp_start = hdr.comp_start;
        m.comp_end = hdr.comp_end;
        m.n_tiles = std::clamp(hdr.n_tiles, 0, MAX_HDR_TILES);
        std::memcpy(m.tiles, hdr.tiles, static_cast<size_t>(m.n_tiles) * sizeof(int));
        m.ple_last_ids[0] = hdr.ple_last_ids[0];
        m.ple_last_ids[1] = hdr.ple_last_ids[1];
        m.kv_has_exact_mask = (hdr.flags & 1u) != 0;
        m.last_epoch = ++epoch_;
        m.file_bytes = static_cast<uint64_t>(st.st_size);
        st_index_[h] = m;
        st_gen_[h] = next_gen_++;
        bytes += m.file_bytes;
    }

    // Prune stale pre-restart GDN checkpoints (.f16 only).
    for (const auto& ent : fs::directory_iterator(gdn_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        if (has_suffix(ent.path().filename().string(), ".f16")) {
            (void)unlink_spill_file(ent.path().string());
        }
    }

    if (scan_siblings_) {
        scan_sibling_fp_dirs();
    }
    scan_sessions_locked();

    uint64_t active_sum = 0;
    for (const auto& kv : kv_index_) active_sum += kv.second.file_bytes;
    for (const auto& st : st_index_) active_sum += st.second.file_bytes;
    total_bytes_.store(active_sum + foreign_bytes_);
    protect_epoch_ = epoch_;

    std::vector<UnlinkItem> manifests;
    std::vector<UnlinkItem> files;
    collect_trim_locked(static_cast<uint64_t>(max_bytes_), /*use_headroom=*/true, manifests, files);
    execute_unlinks(manifests, files);
}

void PrefixDiskSpill::scan_sibling_fp_dirs() {
    std::error_code ec;
    const fs::path cur_dir = fs::path(dir_);
    const fs::path parent = cur_dir.parent_path();
    if (parent.empty() || !fs::exists(parent, ec) || ec) return;
    const fs::path cur_canon = fs::weakly_canonical(cur_dir, ec);
    if (ec) return;

    for (const auto& ent : fs::directory_iterator(parent, ec)) {
        if (ec || !ent.is_directory(ec)) continue;
        std::error_code cec;
        const fs::path sib = ent.path();
        if (!is_16_hex_dirname(sib.filename().string())) continue;
        if (fs::weakly_canonical(sib, cec) == cur_canon || cec) continue;

        const std::string sib_lock = (sib / ".lock").string();
        {
            SiblingLockGuard guard;
            if (!guard.try_lock_if_exists(sib_lock)) continue;
            for (const char* sub : {"kv", "st"}) {
                const bool is_st = (std::strcmp(sub, "st") == 0);
                const char* expected_ext = is_st ? ".st" : ".kv";
                const fs::path sd = sib / sub;
                std::error_code sec;
                if (!fs::exists(sd, sec) || sec || !fs::is_directory(sd, sec)) continue;
                for (const auto& fe : fs::directory_iterator(sd, sec)) {
                    if (sec || !fe.is_regular_file(sec)) continue;
                    if (is_temp_spill_file(fe.path())) continue;
                    const std::string fname = fe.path().filename().string();
                    if (!has_suffix(fname, expected_ext)) continue;
                    const std::string p = fe.path().string();
                    int fd = spill_open(p, O_RDONLY);
                    if (fd < 0) continue;
                    struct stat st{};
                    bool valid_hdr = false;
                    Hash128 fh{};
                    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                        if (is_st) {
                            DiskStateHeader hdr{};
                            valid_hdr = pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                                        hdr.magic == STATE_MAGIC &&
                                        hdr.version == FORMAT_VER &&
                                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + hdr.payload_bytes;
                            fh = Hash128{hdr.hash_hi, hdr.hash_lo};
                        } else {
                            DiskKvHeader hdr{};
                            valid_hdr = pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                                        hdr.magic == KV_MAGIC &&
                                        hdr.version == FORMAT_VER &&
                                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + hdr.payload_bytes;
                            fh = Hash128{hdr.hash_hi, hdr.hash_lo};
                        }
                    }
                    ::close(fd);
                    if (!valid_hdr) continue;
                    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
                    const size_t idx = foreign_files_.size();
                    foreign_files_.push_back(ForeignFile{p, sib_lock, fh, is_st, fsz, static_cast<int64_t>(st.st_mtime)});
                    if (is_st) foreign_st_idx_[fh] = idx;
                    else       foreign_kv_idx_[fh] = idx;
                    foreign_bytes_ += fsz;
                }
            }
            scan_sessions_from_dir_locked((sib / "sessions").string(), sib_lock);
        }
    }
}

void PrefixDiskSpill::remove_foreign_file_locked(const std::string& path) {
    bool removed = false;
    for (auto it = foreign_files_.begin(); it != foreign_files_.end(); ) {
        if (it->path == path) {
            const uint64_t sz = it->file_bytes;
            foreign_bytes_ = (foreign_bytes_ > sz) ? (foreign_bytes_ - sz) : 0;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = foreign_files_.erase(it);
            removed = true;
        } else {
            ++it;
        }
    }
    if (removed) {
        foreign_kv_idx_.clear();
        foreign_st_idx_.clear();
        for (size_t i = 0; i < foreign_files_.size(); ++i) {
            if (foreign_files_[i].is_state) foreign_st_idx_[foreign_files_[i].hash] = i;
            else                            foreign_kv_idx_[foreign_files_[i].hash] = i;
        }
    }
}

bool PrefixDiskSpill::enqueue_impl(
    bool is_state, Hash128 hash,
    const KvDiskMeta* kv_meta, const StateDiskMeta* st_meta,
    const void* raw_payload, size_t payload_bytes,
    std::shared_ptr<const std::vector<uint8_t>> shared_payload)
{
    const size_t expect_sz = is_state ? state_payload_bytes_ : kv_payload_bytes_;
    if (!enabled()) return false;
    if (shared_payload) {
        if (shared_payload->size() != expect_sz) return false;
        payload_bytes = shared_payload->size();
    } else {
        if (!raw_payload || payload_bytes != expect_sz) return false;
    }

    const size_t hdr_bytes = is_state ? sizeof(DiskStateHeader) : sizeof(DiskKvHeader);
    std::unique_lock<std::mutex> lk(mtx_);
    if (stop_) return false;

    const size_t start_idx = writer_busy_ ? 1 : 0;
    for (size_t i = pending_.size(); i > start_idx; --i) {
        auto& pw = pending_[i - 1];
        if (pw.is_state == is_state && pw.hash == hash) {
            if (is_state) {
                pw.st_meta = *st_meta;
                pw.st_meta.last_epoch = ++epoch_;
                pw.st_meta.file_bytes = hdr_bytes + payload_bytes;
            } else {
                pw.kv_meta = *kv_meta;
                pw.kv_meta.last_epoch = ++epoch_;
                pw.kv_meta.file_bytes = hdr_bytes + payload_bytes;
            }
            if (shared_payload) {
                pw.shared_payload = std::move(shared_payload);
                pw.payload.clear();
            } else {
                pw.shared_payload.reset();
                pw.payload.resize(payload_bytes);
                std::memcpy(pw.payload.data(), raw_payload, payload_bytes);
            }
            return true;
        }
    }

    auto can_enqueue = [&]() {
        if (stop_) return true;
        if (max_pending_bytes_ == 0) return pending_.size() < MAX_PENDING_WRITES;
        return pending_.empty() || (pending_bytes_ + payload_bytes <= max_pending_bytes_);
    };
    if (!can_enqueue()) {
        ++enqueuer_waiting_;
        cv_.notify_one(); // wake writer thread to drain even if writes_deferred_ is true
        cv_space_.wait(lk, can_enqueue);
        --enqueuer_waiting_;
    }
    if (stop_) return false;

    PendingWrite pw;
    pw.is_state = is_state;
    pw.hash = hash;
    if (is_state) {
        pw.st_meta = *st_meta;
        pw.st_meta.last_epoch = ++epoch_;
        pw.st_meta.file_bytes = hdr_bytes + payload_bytes;
    } else {
        pw.kv_meta = *kv_meta;
        pw.kv_meta.last_epoch = ++epoch_;
        pw.kv_meta.file_bytes = hdr_bytes + payload_bytes;
    }
    if (shared_payload) {
        pw.shared_payload = std::move(shared_payload);
    } else {
        pw.payload.resize(payload_bytes);
        std::memcpy(pw.payload.data(), raw_payload, payload_bytes);
    }
    pending_bytes_ += payload_bytes;
    pending_.push_back(std::move(pw));
    cv_.notify_one();
    return true;
}

bool PrefixDiskSpill::enqueue_kv(Hash128 hash, const KvDiskMeta& meta,
                                 const void* payload, size_t payload_bytes) {
    return enqueue_impl(false, hash, &meta, nullptr, payload, payload_bytes, nullptr);
}

bool PrefixDiskSpill::enqueue_state(Hash128 hash, const StateDiskMeta& meta,
                                    const void* payload, size_t payload_bytes) {
    return enqueue_impl(true, hash, nullptr, &meta, payload, payload_bytes, nullptr);
}

bool PrefixDiskSpill::enqueue_kv_shared(Hash128 hash, const KvDiskMeta& meta,
                                        std::shared_ptr<const std::vector<uint8_t>> payload) {
    return enqueue_impl(false, hash, &meta, nullptr, nullptr, 0, std::move(payload));
}

bool PrefixDiskSpill::enqueue_state_shared(Hash128 hash, const StateDiskMeta& meta,
                                           std::shared_ptr<const std::vector<uint8_t>> payload) {
    return enqueue_impl(true, hash, nullptr, &meta, nullptr, 0, std::move(payload));
}

void PrefixDiskSpill::writer_loop() {
    while (true) {
        const PendingWrite* pw_ptr = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() {
                return stop_ || flush_requested_ ||
                       (!pending_.empty() &&
                        (!writes_deferred_.load(std::memory_order_acquire) || enqueuer_waiting_ > 0));
            });
            if (stop_ && pending_.empty()) return;
            if (pending_.empty()) {
                cv_done_.notify_all();
                continue;
            }
            pw_ptr = &pending_.front();
            writer_busy_ = true;
        }
        write_one(*pw_ptr);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            const size_t popped_bytes = pending_.front().data_size();
            pending_.pop_front();
            pending_bytes_ = (pending_bytes_ > popped_bytes) ? (pending_bytes_ - popped_bytes) : 0;
            cv_space_.notify_all();
#if defined(__linux__)
            if (pending_.empty()) {
                // writer_busy_ stays true so flush() still waits until the burst is durable.
                lk.unlock();
                const int dfd = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY);
                const bool synced = (dfd >= 0) && (::syncfs(dfd) == 0);
                const int err = errno;
                if (dfd >= 0) ::close(dfd);
                lk.lock();
                if (!synced) {
                    write_errors_.fetch_add(1, std::memory_order_relaxed);
                    last_write_failed_.store(true, std::memory_order_relaxed);
                    last_error_ = std::string("syncfs: ") + std::strerror(err);
                }
            }
#endif
            writer_busy_ = false;
            if (pending_.empty()) cv_done_.notify_all();
        }
    }
}

void PrefixDiskSpill::write_one(const PendingWrite& pw) {
    std::vector<UnlinkItem> manifests_to_unlink;
    std::vector<UnlinkItem> files_to_unlink;
    const uint8_t* data = pw.data_ptr();
    const size_t dsz = pw.data_size();

    if (!pw.is_state) {
        DiskKvHeader hdr{};
        hdr.magic = KV_MAGIC;
        hdr.version = FORMAT_VER;
        hdr.hash_hi = pw.hash.hi;
        hdr.hash_lo = pw.hash.lo;
        hdr.parent_hi = pw.kv_meta.parent_hash.hi;
        hdr.parent_lo = pw.kv_meta.parent_hash.lo;
        hdr.prefix_tokens = pw.kv_meta.prefix_tokens;
        hdr.flags = (pw.kv_meta.has_exact_mask ? 1u : 0u) | (kv_layout_tag_ << KV_LAYOUT_SHIFT);
        std::memcpy(hdr.exact_mask, pw.kv_meta.exact_mask, sizeof(hdr.exact_mask));
        hdr.payload_bytes = dsz;
        hdr.payload_checksum = compute_payload_checksum(data, dsz);
        hdr.model_fp = model_fp_;

        const std::string path = kv_path(pw.hash);
        const WriteFileResult wres = atomic_write_file(path, &hdr, sizeof(hdr), data, dsz);
        if (!wres.committed) {
            write_errors_.fetch_add(1, std::memory_order_relaxed);
            last_write_failed_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "[PrefixSpill] Error: failed to persist KV %s: %s\n",
                         path.c_str(), wres.error.c_str());
            std::lock_guard<std::mutex> lk(mtx_);
            last_error_ = wres.error;
        } else {
            if (!wres.dir_synced) {
                write_errors_.fetch_add(1, std::memory_order_relaxed);
                last_write_failed_.store(true, std::memory_order_relaxed);
            } else {
                last_write_failed_.store(false, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(mtx_);
            if (!wres.dir_synced) last_error_ = wres.error;
            remove_foreign_file_locked(path);
            auto it = kv_index_.find(pw.hash);
            uint64_t new_sz = sizeof(hdr) + dsz;
            if (it == kv_index_.end()) {
                total_bytes_.fetch_add(new_sz, std::memory_order_relaxed);
            } else {
                const uint64_t old_sz = it->second.file_bytes;
                if (new_sz != old_sz) {
                    const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                    total_bytes_.store((cur > old_sz ? cur - old_sz : 0) + new_sz, std::memory_order_relaxed);
                }
            }
            KvDiskMeta m = pw.kv_meta;
            m.file_bytes = new_sz;
            m.last_epoch = ++epoch_;
            kv_index_[pw.hash] = m;
            kv_gen_[pw.hash] = next_gen_++;
            l3_spills_.fetch_add(1, std::memory_order_relaxed);
            if (total_bytes_.load(std::memory_order_relaxed) > static_cast<uint64_t>(max_bytes_)) {
                collect_trim_locked(static_cast<uint64_t>(max_bytes_), /*use_headroom=*/true,
                                    manifests_to_unlink, files_to_unlink);
            }
        }
    } else {
        DiskStateHeader hdr{};
        hdr.magic = STATE_MAGIC;
        hdr.version = FORMAT_VER;
        hdr.hash_hi = pw.hash.hi;
        hdr.hash_lo = pw.hash.lo;
        hdr.parent_hi = pw.st_meta.parent_hash.hi;
        hdr.parent_lo = pw.st_meta.parent_hash.lo;
        hdr.prefix_tokens = pw.st_meta.prefix_tokens;
        hdr.comp_start = pw.st_meta.comp_start;
        hdr.comp_end = pw.st_meta.comp_end;
        hdr.n_tiles = std::clamp(pw.st_meta.n_tiles, 0, MAX_HDR_TILES);
        hdr.flags = (pw.st_meta.kv_has_exact_mask ? 1u : 0u) | (kv_layout_tag_ << KV_LAYOUT_SHIFT);
        hdr.ple_last_ids[0] = pw.st_meta.ple_last_ids[0];
        hdr.ple_last_ids[1] = pw.st_meta.ple_last_ids[1];
        hdr.payload_bytes = dsz;
        hdr.payload_checksum = compute_payload_checksum(data, dsz);
        hdr.model_fp = model_fp_;
        std::memcpy(hdr.tiles, pw.st_meta.tiles, static_cast<size_t>(hdr.n_tiles) * sizeof(int));

        const std::string path = state_path(pw.hash);
        const WriteFileResult wres = atomic_write_file(path, &hdr, sizeof(hdr), data, dsz);
        if (!wres.committed) {
            write_errors_.fetch_add(1, std::memory_order_relaxed);
            last_write_failed_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "[PrefixSpill] Error: failed to persist state %s: %s\n",
                         path.c_str(), wres.error.c_str());
            std::lock_guard<std::mutex> lk(mtx_);
            last_error_ = wres.error;
        } else {
            if (!wres.dir_synced) {
                write_errors_.fetch_add(1, std::memory_order_relaxed);
                last_write_failed_.store(true, std::memory_order_relaxed);
            } else {
                last_write_failed_.store(false, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(mtx_);
            if (!wres.dir_synced) last_error_ = wres.error;
            remove_foreign_file_locked(path);
            auto it = st_index_.find(pw.hash);
            uint64_t new_sz = sizeof(hdr) + dsz;
            if (it == st_index_.end()) {
                total_bytes_.fetch_add(new_sz, std::memory_order_relaxed);
            } else {
                const uint64_t old_sz = it->second.file_bytes;
                if (new_sz != old_sz) {
                    const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                    total_bytes_.store((cur > old_sz ? cur - old_sz : 0) + new_sz, std::memory_order_relaxed);
                }
            }
            StateDiskMeta m = pw.st_meta;
            m.file_bytes = new_sz;
            m.last_epoch = ++epoch_;
            st_index_[pw.hash] = m;
            st_gen_[pw.hash] = next_gen_++;
            l3_spills_.fetch_add(1, std::memory_order_relaxed);
            if (total_bytes_.load(std::memory_order_relaxed) > static_cast<uint64_t>(max_bytes_)) {
                collect_trim_locked(static_cast<uint64_t>(max_bytes_), /*use_headroom=*/true,
                                    manifests_to_unlink, files_to_unlink);
            }
        }
    }

    // Perform ALL filesystem unlink() calls outside mtx_!
    if (!manifests_to_unlink.empty() || !files_to_unlink.empty()) {
        execute_unlinks(manifests_to_unlink, files_to_unlink);
    }
}

void PrefixDiskSpill::collect_trim_locked(
    uint64_t limit_bytes,
    bool use_headroom,
    std::vector<UnlinkItem>& out_manifests,
    std::vector<UnlinkItem>& out_files)
{
    uint64_t total = total_bytes_.load(std::memory_order_relaxed);
    if (total <= limit_bytes) return;
    const uint64_t target = use_headroom ? (limit_bytes - limit_bytes / 10) : limit_bytes;

    // 1. Orphan foreign files first (O(N log N) single sort).
    std::vector<uint8_t> foreign_drop(foreign_files_.size(), 0);
    struct ForeignCand { size_t idx; int64_t mtime; };
    std::vector<ForeignCand> f_orphans;
    f_orphans.reserve(foreign_files_.size());
    for (size_t i = 0; i < foreign_files_.size(); ++i) {
        const auto& ff = foreign_files_[i];
        const bool referenced = ff.is_state
            ? (st_refs_.find(ff.hash) != st_refs_.end())
            : (kv_refs_.find(ff.hash) != kv_refs_.end());
        if (!referenced) {
            f_orphans.push_back({i, ff.mtime_sec});
        }
    }
    if (!f_orphans.empty()) {
        std::sort(f_orphans.begin(), f_orphans.end(),
                  [](const ForeignCand& a, const ForeignCand& b) { return a.mtime < b.mtime; });
        for (const auto& fc : f_orphans) {
            if (total <= target) break;
            const auto& ff = foreign_files_[fc.idx];
            foreign_drop[fc.idx] = 1;
            out_files.push_back(UnlinkItem{
                ff.path, ff.sib_lock_path, ff.file_bytes,
                /*is_manifest=*/false, /*is_foreign=*/true, ff.is_state,
                ff.hash, {}, {}, ff.mtime_sec
            });
            total = (total > ff.file_bytes) ? (total - ff.file_bytes) : 0;
            foreign_bytes_ = (foreign_bytes_ > ff.file_bytes) ? (foreign_bytes_ - ff.file_bytes) : 0;
        }
    }

    // 2. Orphan active KV/State entries (refcount == 0) with last_epoch <= protect_epoch_,
    //    sorted ONCE oldest-first (O(N log N)). Fresh in-flight orphans (last_epoch > protect_epoch_)
    //    are deferred to Step 4 so old non-in_use sessions are evicted before unmanifested active blocks.
    struct OrphanCand {
        bool is_state;
        Hash128 hash;
        uint64_t epoch;
        uint64_t file_bytes;
    };
    std::vector<OrphanCand> protected_orphans;
    if (total > target) {
        std::vector<OrphanCand> orphans;
        orphans.reserve(kv_index_.size() + st_index_.size());
        for (const auto& kv : kv_index_) {
            if (kv_refs_.find(kv.first) == kv_refs_.end()) {
                OrphanCand oc{false, kv.first, kv.second.last_epoch, kv.second.file_bytes};
                if (oc.epoch > protect_epoch_) protected_orphans.push_back(oc);
                else                           orphans.push_back(oc);
            }
        }
        for (const auto& st : st_index_) {
            if (st_refs_.find(st.first) == st_refs_.end()) {
                OrphanCand oc{true, st.first, st.second.last_epoch, st.second.file_bytes};
                if (oc.epoch > protect_epoch_) protected_orphans.push_back(oc);
                else                           orphans.push_back(oc);
            }
        }
        std::sort(orphans.begin(), orphans.end(),
                  [](const OrphanCand& a, const OrphanCand& b) { return a.epoch < b.epoch; });
        for (const auto& oc : orphans) {
            if (total <= target) break;
            if (!oc.is_state) {
                auto it = kv_index_.find(oc.hash);
                if (it == kv_index_.end()) continue;
                out_files.push_back(UnlinkItem{
                    kv_path(oc.hash), {}, it->second.file_bytes,
                    false, false, false, oc.hash, it->second, {}, 0
                });
                kv_index_.erase(it);
                total = (total > oc.file_bytes) ? (total - oc.file_bytes) : 0;
            } else {
                auto it = st_index_.find(oc.hash);
                if (it == st_index_.end()) continue;
                out_files.push_back(UnlinkItem{
                    state_path(oc.hash), {}, it->second.file_bytes,
                    false, false, true, oc.hash, {}, it->second, 0
                });
                st_index_.erase(it);
                total = (total > oc.file_bytes) ? (total - oc.file_bytes) : 0;
            }
        }
    }

    // 3. Whole non-in_use sessions (unified across all models/KV formats), sorted ONCE oldest-first.
    if (total > target && !sessions_.empty()) {
        struct SessCand {
            Hash128 leaf;
            int64_t last_used;
            uint64_t seq;
        };
        std::vector<SessCand> cands;
        cands.reserve(sessions_.size());
        for (const auto& kv : sessions_) {
            if (!kv.second.in_use) {
                cands.push_back({kv.first, kv.second.last_used_unix, kv.second.seq});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const SessCand& a, const SessCand& b) {
            if (a.last_used != b.last_used) return a.last_used < b.last_used;
            return a.seq < b.seq;
        });
        for (const auto& sc : cands) {
            if (total <= target) break;
            auto sit = sessions_.find(sc.leaf);
            if (sit == sessions_.end() || sit->second.in_use) continue;
            // Manifest MUST be unlinked first so a crash leaves only harmless orphans.
            out_manifests.push_back(UnlinkItem{
                sit->second.manifest_path, sit->second.sib_lock_path, 0, true, sit->second.is_foreign, false, sc.leaf, {}, {}, 0
            });
            for (const Hash128& h : sit->second.blocks) {
                auto rit = kv_refs_.find(h);
                if (rit != kv_refs_.end()) {
                    if (rit->second <= 1) {
                        kv_refs_.erase(rit);
                        auto kit = kv_index_.find(h);
                        if (kit != kv_index_.end()) {
                            const uint64_t sz = kit->second.file_bytes;
                            out_files.push_back(UnlinkItem{
                                kv_path(h), {}, sz, false, false, false, h, kit->second, {}, 0
                            });
                            kv_index_.erase(kit);
                            total = (total > sz) ? (total - sz) : 0;
                        } else if (auto fit = foreign_kv_idx_.find(h); fit != foreign_kv_idx_.end()) {
                            const size_t idx = fit->second;
                            if (idx < foreign_files_.size() && !foreign_drop[idx]) {
                                foreign_drop[idx] = 1;
                                const auto& ff = foreign_files_[idx];
                                out_files.push_back(UnlinkItem{
                                    ff.path, ff.sib_lock_path, ff.file_bytes,
                                    false, true, false, ff.hash, {}, {}, ff.mtime_sec
                                });
                                total = (total > ff.file_bytes) ? (total - ff.file_bytes) : 0;
                                foreign_bytes_ = (foreign_bytes_ > ff.file_bytes) ? (foreign_bytes_ - ff.file_bytes) : 0;
                            }
                        }
                    } else {
                        --rit->second;
                    }
                }
            }
            for (const Hash128& h : sit->second.states) {
                auto rit = st_refs_.find(h);
                if (rit != st_refs_.end()) {
                    if (rit->second <= 1) {
                        st_refs_.erase(rit);
                        auto stit = st_index_.find(h);
                        if (stit != st_index_.end()) {
                            const uint64_t sz = stit->second.file_bytes;
                            out_files.push_back(UnlinkItem{
                                state_path(h), {}, sz, false, false, true, h, {}, stit->second, 0
                            });
                            st_index_.erase(stit);
                            total = (total > sz) ? (total - sz) : 0;
                        } else if (auto fit = foreign_st_idx_.find(h); fit != foreign_st_idx_.end()) {
                            const size_t idx = fit->second;
                            if (idx < foreign_files_.size() && !foreign_drop[idx]) {
                                foreign_drop[idx] = 1;
                                const auto& ff = foreign_files_[idx];
                                out_files.push_back(UnlinkItem{
                                    ff.path, ff.sib_lock_path, ff.file_bytes,
                                    false, true, true, ff.hash, {}, {}, ff.mtime_sec
                                });
                                total = (total > ff.file_bytes) ? (total - ff.file_bytes) : 0;
                                foreign_bytes_ = (foreign_bytes_ > ff.file_bytes) ? (foreign_bytes_ - ff.file_bytes) : 0;
                            }
                        }
                    } else {
                        --rit->second;
                    }
                }
            }
            sessions_.erase(sit);
        }
    }

    // 4. Fallback: evict protected fresh orphans ONLY if still over target after Step 3.
    if (total > target && !protected_orphans.empty()) {
        std::sort(protected_orphans.begin(), protected_orphans.end(),
                  [](const OrphanCand& a, const OrphanCand& b) { return a.epoch < b.epoch; });
        for (const auto& oc : protected_orphans) {
            if (total <= target) break;
            if (!oc.is_state) {
                auto it = kv_index_.find(oc.hash);
                if (it == kv_index_.end()) continue;
                out_files.push_back(UnlinkItem{
                    kv_path(oc.hash), {}, it->second.file_bytes,
                    false, false, false, oc.hash, it->second, {}, 0
                });
                kv_index_.erase(it);
                total = (total > oc.file_bytes) ? (total - oc.file_bytes) : 0;
            } else {
                auto it = st_index_.find(oc.hash);
                if (it == st_index_.end()) continue;
                out_files.push_back(UnlinkItem{
                    state_path(oc.hash), {}, it->second.file_bytes,
                    false, false, true, oc.hash, {}, it->second, 0
                });
                st_index_.erase(it);
                total = (total > oc.file_bytes) ? (total - oc.file_bytes) : 0;
            }
        }
    }

    // Compact foreign_files_ once in O(N) if any entries were dropped.
    bool any_dropped = false;
    for (uint8_t d : foreign_drop) {
        if (d) { any_dropped = true; break; }
    }
    if (any_dropped) {
        std::vector<ForeignFile> kept;
        kept.reserve(foreign_files_.size());
        foreign_kv_idx_.clear();
        foreign_st_idx_.clear();
        for (size_t i = 0; i < foreign_files_.size(); ++i) {
            if (!foreign_drop[i]) {
                const size_t ni = kept.size();
                if (foreign_files_[i].is_state) foreign_st_idx_[foreign_files_[i].hash] = ni;
                else                            foreign_kv_idx_[foreign_files_[i].hash] = ni;
                kept.push_back(std::move(foreign_files_[i]));
            }
        }
        foreign_files_.swap(kept);
    }

    total_bytes_.store(total, std::memory_order_relaxed);
}

void PrefixDiskSpill::execute_unlinks(
    const std::vector<UnlinkItem>& manifests,
    const std::vector<UnlinkItem>& files,
    std::vector<std::string>* out_unlinked)
{
    // Crash-safety: unlink session manifests FIRST so a crash only leaves harmless orphans.
    // Re-check under mtx_ before each unlink so a concurrently re-published session or
    // re-enqueued/re-indexed block is never deleted (acquire SiblingLockGuard before mtx_).
    for (const auto& m : manifests) {
        if (m.path.empty()) continue;
        SiblingLockGuard guard;
        if (!m.sib_lock_path.empty() && !guard.try_lock_if_exists(m.sib_lock_path)) {
            continue;
        }
        bool skipped = false;
        bool unlinked = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!m.hash.is_zero() && sessions_.find(m.hash) != sessions_.end()) {
                skipped = true;
            } else {
                unlinked = unlink_spill_file(m.path);
            }
        }
        if (!skipped && unlinked && out_unlinked) out_unlinked->push_back(m.path);
    }
    std::vector<UnlinkItem> failed;
    for (const auto& f : files) {
        if (f.path.empty()) continue;
        SiblingLockGuard guard;
        if (!f.sib_lock_path.empty() && !guard.try_lock_if_exists(f.sib_lock_path)) {
            failed.push_back(f);
            continue;
        }
        bool skipped = false;
        bool unlinked = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!f.hash.is_zero()) {
                const bool indexed = f.is_foreign
                    ? (f.is_state
                        ? (foreign_st_idx_.find(f.hash) != foreign_st_idx_.end() ||
                           st_index_.find(f.hash) != st_index_.end())
                        : (foreign_kv_idx_.find(f.hash) != foreign_kv_idx_.end() ||
                           kv_index_.find(f.hash) != kv_index_.end()))
                    : (f.is_state
                        ? (st_index_.find(f.hash) != st_index_.end())
                        : (kv_index_.find(f.hash) != kv_index_.end()));
                const bool referenced = f.is_state
                    ? (st_refs_.find(f.hash) != st_refs_.end())
                    : (kv_refs_.find(f.hash) != kv_refs_.end());
                if (indexed || referenced || has_pending_locked(f.is_state, f.hash)) {
                    skipped = true;
                }
            } else if (!f.is_manifest && !f.is_foreign) {
                if (gdn_files_.find(f.path) != gdn_files_.end()) {
                    skipped = true;
                }
            }
            if (!skipped) {
                unlinked = unlink_spill_file(f.path);
            }
        }
        if (skipped) continue;
        if (unlinked) {
            if (out_unlinked) out_unlinked->push_back(f.path);
        } else {
            failed.push_back(f);
        }
    }
    if (!failed.empty()) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto& f : failed) {
            if (f.is_foreign) {
                const bool exists = f.is_state
                    ? (foreign_st_idx_.find(f.hash) != foreign_st_idx_.end() ||
                       st_index_.find(f.hash) != st_index_.end())
                    : (foreign_kv_idx_.find(f.hash) != foreign_kv_idx_.end() ||
                       kv_index_.find(f.hash) != kv_index_.end());
                if (!exists) {
                    const size_t idx = foreign_files_.size();
                    foreign_files_.push_back(ForeignFile{f.path, f.sib_lock_path, f.hash, f.is_state, f.file_bytes, f.mtime_sec});
                    if (f.is_state) foreign_st_idx_[f.hash] = idx;
                    else            foreign_kv_idx_[f.hash] = idx;
                    foreign_bytes_ += f.file_bytes;
                    total_bytes_.fetch_add(f.file_bytes, std::memory_order_relaxed);
                }
            } else if (!f.hash.is_zero()) {
                if (f.is_state) {
                    if (st_index_.find(f.hash) == st_index_.end() && !has_pending_locked(true, f.hash)) {
                        st_index_[f.hash] = f.st_meta;
                        total_bytes_.fetch_add(f.file_bytes, std::memory_order_relaxed);
                    }
                } else {
                    if (kv_index_.find(f.hash) == kv_index_.end() && !has_pending_locked(false, f.hash)) {
                        kv_index_[f.hash] = f.kv_meta;
                        total_bytes_.fetch_add(f.file_bytes, std::memory_order_relaxed);
                    }
                }
            }
        }
    }
}

void PrefixDiskSpill::enforce_disk_budget_locked() {
    std::vector<UnlinkItem> manifests;
    std::vector<UnlinkItem> files;
    collect_trim_locked(static_cast<uint64_t>(max_bytes_), /*use_headroom=*/true, manifests, files);
    if (!manifests.empty() || !files.empty()) {
        execute_unlinks(manifests, files);
    }
}

void PrefixDiskSpill::trim(uint64_t limit_bytes, std::vector<std::string>* out_unlinked) {
    if (!enabled()) return;
    std::vector<UnlinkItem> manifests;
    std::vector<UnlinkItem> files;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        collect_trim_locked(limit_bytes, /*use_headroom=*/true, manifests, files);
    }
    if (!manifests.empty() || !files.empty()) {
        execute_unlinks(manifests, files, out_unlinked);
    }
}

PrefixDiskSpill::TrimPreview PrefixDiskSpill::preview_trim(uint64_t new_limit_bytes) const {
    TrimPreview pv;
    pv.limit_bytes = new_limit_bytes;
    std::lock_guard<std::mutex> lk(mtx_);
    uint64_t total = total_bytes_.load(std::memory_order_relaxed);
    pv.used_bytes = total;
    pv.session_count = sessions_.size();
    int64_t oldest = 0;
    for (const auto& kv : sessions_) {
        if (oldest == 0 || kv.second.last_used_unix < oldest) {
            oldest = kv.second.last_used_unix;
        }
    }
    pv.oldest_unix = oldest;
    if (total <= new_limit_bytes) return pv;
    const uint64_t target = new_limit_bytes - new_limit_bytes / 10;

    // Simulate orphan deletions first, mirroring collect_trim_locked's protect_epoch_ rule.
    uint64_t sim_total = total;
    for (const auto& ff : foreign_files_) {
        if (sim_total <= target) break;
        const bool referenced = ff.is_state
            ? (st_refs_.find(ff.hash) != st_refs_.end())
            : (kv_refs_.find(ff.hash) != kv_refs_.end());
        if (!referenced) {
            const uint64_t sz = ff.file_bytes;
            sim_total = (sim_total > sz) ? (sim_total - sz) : 0;
            pv.would_free_bytes += sz;
        }
    }
    struct SimOrphan {
        uint64_t epoch;
        uint64_t file_bytes;
    };
    std::vector<SimOrphan> sim_protected_orphans;
    if (sim_total > target) {
        std::vector<SimOrphan> sim_orphans;
        sim_orphans.reserve(kv_index_.size() + st_index_.size());
        for (const auto& kv : kv_index_) {
            if (kv_refs_.find(kv.first) == kv_refs_.end()) {
                SimOrphan o{kv.second.last_epoch, kv.second.file_bytes};
                if (o.epoch > protect_epoch_) sim_protected_orphans.push_back(o);
                else                          sim_orphans.push_back(o);
            }
        }
        for (const auto& st : st_index_) {
            if (st_refs_.find(st.first) == st_refs_.end()) {
                SimOrphan o{st.second.last_epoch, st.second.file_bytes};
                if (o.epoch > protect_epoch_) sim_protected_orphans.push_back(o);
                else                          sim_orphans.push_back(o);
            }
        }
        std::sort(sim_orphans.begin(), sim_orphans.end(),
                  [](const SimOrphan& a, const SimOrphan& b) { return a.epoch < b.epoch; });
        for (const auto& o : sim_orphans) {
            if (sim_total <= target) break;
            sim_total = (sim_total > o.file_bytes) ? (sim_total - o.file_bytes) : 0;
            pv.would_free_bytes += o.file_bytes;
        }
    }
    if (sim_total > target && !sessions_.empty()) {
        std::unordered_map<Hash128, uint32_t, Hash128Hasher> tmp_kv_refs = kv_refs_;
        std::unordered_map<Hash128, uint32_t, Hash128Hasher> tmp_st_refs = st_refs_;
        std::vector<const SessionRecord*> cands;
        cands.reserve(sessions_.size());
        for (const auto& kv : sessions_) {
            if (!kv.second.in_use) cands.push_back(&kv.second);
        }
        std::sort(cands.begin(), cands.end(), [](const SessionRecord* a, const SessionRecord* b) {
            if (a->last_used_unix != b->last_used_unix) return a->last_used_unix < b->last_used_unix;
            return a->seq < b->seq;
        });
        for (const SessionRecord* s : cands) {
            if (sim_total <= target) break;
            ++pv.would_delete_sessions;
            for (const Hash128& h : s->blocks) {
                auto rit = tmp_kv_refs.find(h);
                if (rit != tmp_kv_refs.end()) {
                    if (rit->second <= 1) {
                        tmp_kv_refs.erase(rit);
                        uint64_t sz = 0;
                        if (auto kit = kv_index_.find(h); kit != kv_index_.end()) sz = kit->second.file_bytes;
                        else if (auto fit = foreign_kv_idx_.find(h); fit != foreign_kv_idx_.end() && fit->second < foreign_files_.size())
                            sz = foreign_files_[fit->second].file_bytes;
                        sim_total = (sim_total > sz) ? (sim_total - sz) : 0;
                        pv.would_free_bytes += sz;
                    } else {
                        --rit->second;
                    }
                }
            }
            for (const Hash128& h : s->states) {
                auto rit = tmp_st_refs.find(h);
                if (rit != tmp_st_refs.end()) {
                    if (rit->second <= 1) {
                        tmp_st_refs.erase(rit);
                        uint64_t sz = 0;
                        if (auto sit = st_index_.find(h); sit != st_index_.end()) sz = sit->second.file_bytes;
                        else if (auto fit = foreign_st_idx_.find(h); fit != foreign_st_idx_.end() && fit->second < foreign_files_.size())
                            sz = foreign_files_[fit->second].file_bytes;
                        sim_total = (sim_total > sz) ? (sim_total - sz) : 0;
                        pv.would_free_bytes += sz;
                    } else {
                        --rit->second;
                    }
                }
            }
        }
    }
    if (sim_total > target && !sim_protected_orphans.empty()) {
        std::sort(sim_protected_orphans.begin(), sim_protected_orphans.end(),
                  [](const SimOrphan& a, const SimOrphan& b) { return a.epoch < b.epoch; });
        for (const auto& o : sim_protected_orphans) {
            if (sim_total <= target) break;
            sim_total = (sim_total > o.file_bytes) ? (sim_total - o.file_bytes) : 0;
            pv.would_free_bytes += o.file_bytes;
        }
    }
    return pv;
}

bool PrefixDiskSpill::set_budget_bytes(uint64_t new_limit_bytes, bool persist) {
    if (!enabled() || new_limit_bytes == 0) return false;
    bool persisted_ok = true;
    if (persist) {
        persisted_ok = save_settings_limit(new_limit_bytes);
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        max_bytes_ = static_cast<size_t>(new_limit_bytes);
        max_bytes_atomic_.store(new_limit_bytes, std::memory_order_relaxed);
    }
    trim(new_limit_bytes);
    return persisted_ok;
}

bool PrefixDiskSpill::has_pending_locked(bool is_state, Hash128 hash) const noexcept {
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
        if (it->is_state == is_state && it->hash == hash) return true;
    }
    return false;
}

bool PrefixDiskSpill::try_handle_bad_kv_locked(Hash128 hash, const std::string& path,
                                               uint64_t read_gen, bool unlink_file) {
    if (has_pending_locked(false, hash)) return false;
    auto it = kv_index_.find(hash);
    if (it == kv_index_.end()) return false;
    auto git = kv_gen_.find(hash);
    const uint64_t cur_gen = (git != kv_gen_.end()) ? git->second : 0;
    if (cur_gen != read_gen) return false;
    bool unlinked = false;
    if (unlink_file) {
        unlinked = unlink_spill_file(path);
    }
    if (unlinked) {
        const uint64_t sz = it->second.file_bytes;
        const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
        total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
    }
    kv_index_.erase(it);
    return true;
}

bool PrefixDiskSpill::try_handle_bad_state_locked(Hash128 hash, const std::string& path,
                                                  uint64_t read_gen, bool unlink_file) {
    if (has_pending_locked(true, hash)) return false;
    auto it = st_index_.find(hash);
    if (it == st_index_.end()) return false;
    auto git = st_gen_.find(hash);
    const uint64_t cur_gen = (git != st_gen_.end()) ? git->second : 0;
    if (cur_gen != read_gen) return false;
    bool unlinked = false;
    if (unlink_file) {
        unlinked = unlink_spill_file(path);
    }
    if (unlinked) {
        const uint64_t sz = it->second.file_bytes;
        const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
        total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
    }
    st_index_.erase(it);
    return true;
}

bool PrefixDiskSpill::has_kv(Hash128 hash, KvDiskMeta* out_meta) const {
    if (!enabled()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
        if (!it->is_state && it->hash == hash) {
            if (out_meta) *out_meta = it->kv_meta;
            return true;
        }
    }
    auto it = kv_index_.find(hash);
    if (it == kv_index_.end()) return false;
    if (out_meta) *out_meta = it->second;
    return true;
}

bool PrefixDiskSpill::has_state(Hash128 hash, StateDiskMeta* out_meta) const {
    if (!enabled()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
        if (it->is_state && it->hash == hash) {
            if (out_meta) *out_meta = it->st_meta;
            return true;
        }
    }
    auto it = st_index_.find(hash);
    if (it == st_index_.end()) return false;
    if (out_meta) *out_meta = it->second;
    return true;
}

bool PrefixDiskSpill::read_kv(Hash128 hash, void* dst_payload, size_t payload_bytes, KvDiskMeta* out_meta) {
    if (!enabled() || !dst_payload || payload_bytes != kv_payload_bytes_) return false;
    uint64_t read_epoch = 0;
    uint64_t read_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
            if (!it->is_state && it->hash == hash) {
                if (it->data_size() != payload_bytes) return false;
                std::memcpy(dst_payload, it->data_ptr(), payload_bytes);
                if (out_meta) *out_meta = it->kv_meta;
                l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = kv_index_.find(hash);
        if (it == kv_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        read_epoch = it->second.last_epoch;
        auto git = kv_gen_.find(hash);
        read_gen = (git != kv_gen_.end()) ? git->second : 0;
    }

    const std::string path = kv_path(hash);
    int fd = spill_open(path, O_RDONLY);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_pending_locked(false, hash)) {
            auto it = kv_index_.find(hash);
            auto git = kv_gen_.find(hash);
            const uint64_t cur_gen = (git != kv_gen_.end()) ? git->second : 0;
            if (it != kv_index_.end() && cur_gen == read_gen) {
                const uint64_t sz = it->second.file_bytes;
                const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                kv_index_.erase(it);
            }
        }
        return false;
    }
    struct stat st{};
    const bool stat_ok = (::fstat(fd, &st) == 0);
    DiskKvHeader hdr{};
    const bool hdr_read = pread_all_fd(fd, &hdr, sizeof(hdr), 0);
    const bool hdr_base_ok = stat_ok && hdr_read &&
                             hdr.magic == KV_MAGIC &&
                             hdr.version == FORMAT_VER &&
                             hdr.hash_hi == hash.hi &&
                             hdr.hash_lo == hash.lo &&
                             hdr.payload_bytes == payload_bytes;
    const bool foreign_scope = hdr_base_ok &&
                               ((((hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK) != kv_layout_tag_) ||
                                (hdr.model_fp != model_fp_));
    const bool size_ok = hdr_base_ok &&
                         (static_cast<uint64_t>(st.st_size) == sizeof(DiskKvHeader) + payload_bytes);
    const bool hdr_struct_ok = hdr_base_ok && size_ok;
    bool payload_ok = false;
    if (hdr_struct_ok && !foreign_scope) {
        payload_ok = pread_all_fd(fd, dst_payload, payload_bytes, static_cast<int64_t>(sizeof(DiskKvHeader))) &&
                     compute_payload_checksum(dst_payload, payload_bytes) == hdr.payload_checksum;
    }
    ::close(fd);
    if (!hdr_struct_ok || foreign_scope || !payload_ok) {
        if (!foreign_scope) {
            std::fprintf(stderr,
                         "[PrefixSpill] Rejecting corrupted KV spill file %s (hdr_ok=%d payload_ok=%d)\n",
                         path.c_str(), hdr_struct_ok ? 1 : 0, payload_ok ? 1 : 0);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        (void)try_handle_bad_kv_locked(hash, path, read_gen, /*unlink_file=*/!foreign_scope);
        return false;
    }
    if (out_meta) {
        KvDiskMeta verified{};
        verified.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        verified.prefix_tokens = hdr.prefix_tokens;
        std::memcpy(verified.exact_mask, hdr.exact_mask, sizeof(verified.exact_mask));
        verified.has_exact_mask = (hdr.flags & 1u) != 0;
        verified.last_epoch = read_epoch;
        verified.file_bytes = static_cast<uint64_t>(st.st_size);
        *out_meta = verified;
    }
    l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::read_state(Hash128 hash, void* dst_payload, size_t payload_bytes, StateDiskMeta* out_meta) {
    if (!enabled() || !dst_payload || payload_bytes != state_payload_bytes_) return false;
    uint64_t read_epoch = 0;
    uint64_t read_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
            if (it->is_state && it->hash == hash) {
                if (it->data_size() != payload_bytes) return false;
                std::memcpy(dst_payload, it->data_ptr(), payload_bytes);
                if (out_meta) *out_meta = it->st_meta;
                l3_state_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = st_index_.find(hash);
        if (it == st_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        read_epoch = it->second.last_epoch;
        auto git = st_gen_.find(hash);
        read_gen = (git != st_gen_.end()) ? git->second : 0;
    }

    const std::string path = state_path(hash);
    int fd = spill_open(path, O_RDONLY);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_pending_locked(true, hash)) {
            auto it = st_index_.find(hash);
            auto git = st_gen_.find(hash);
            const uint64_t cur_gen = (git != st_gen_.end()) ? git->second : 0;
            if (it != st_index_.end() && cur_gen == read_gen) {
                const uint64_t sz = it->second.file_bytes;
                const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                st_index_.erase(it);
            }
        }
        return false;
    }
    struct stat st{};
    const bool stat_ok = (::fstat(fd, &st) == 0);
    DiskStateHeader hdr{};
    const bool hdr_read = pread_all_fd(fd, &hdr, sizeof(hdr), 0);
    const bool hdr_base_ok = stat_ok && hdr_read &&
                             hdr.magic == STATE_MAGIC &&
                             hdr.version == FORMAT_VER &&
                             hdr.hash_hi == hash.hi &&
                             hdr.hash_lo == hash.lo &&
                             hdr.payload_bytes == payload_bytes;
    const bool foreign_scope = hdr_base_ok &&
                               ((((hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK) != kv_layout_tag_) ||
                                (hdr.model_fp != model_fp_));
    const bool size_ok = hdr_base_ok &&
                         (static_cast<uint64_t>(st.st_size) == sizeof(DiskStateHeader) + payload_bytes);
    const bool hdr_struct_ok = hdr_base_ok && size_ok;
    bool payload_ok = false;
    if (hdr_struct_ok && !foreign_scope) {
        payload_ok = pread_all_fd(fd, dst_payload, payload_bytes, static_cast<int64_t>(sizeof(DiskStateHeader))) &&
                     compute_payload_checksum(dst_payload, payload_bytes) == hdr.payload_checksum;
    }
    ::close(fd);
    if (!hdr_struct_ok || foreign_scope || !payload_ok) {
        if (!foreign_scope) {
            std::fprintf(stderr,
                         "[PrefixSpill] Rejecting corrupted state spill file %s (hdr_ok=%d payload_ok=%d)\n",
                         path.c_str(), hdr_struct_ok ? 1 : 0, payload_ok ? 1 : 0);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        (void)try_handle_bad_state_locked(hash, path, read_gen, /*unlink_file=*/!foreign_scope);
        return false;
    }
    if (out_meta) {
        StateDiskMeta verified{};
        verified.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        verified.prefix_tokens = hdr.prefix_tokens;
        verified.comp_start = hdr.comp_start;
        verified.comp_end = hdr.comp_end;
        verified.n_tiles = std::clamp(hdr.n_tiles, 0, MAX_HDR_TILES);
        std::memcpy(verified.tiles, hdr.tiles, static_cast<size_t>(verified.n_tiles) * sizeof(int));
        verified.ple_last_ids[0] = hdr.ple_last_ids[0];
        verified.ple_last_ids[1] = hdr.ple_last_ids[1];
        verified.kv_has_exact_mask = (hdr.flags & 1u) != 0;
        verified.last_epoch = read_epoch;
        verified.file_bytes = static_cast<uint64_t>(st.st_size);
        *out_meta = verified;
    }
    l3_state_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::write_gdn_ckpt(Hash128 root_hash, int pos, const void* f16_data, size_t bytes) {
    if (!enabled() || !f16_data || bytes == 0) return false;
    const std::string p = gdn_path(root_hash, pos);
    const WriteFileResult wres = atomic_write_file(p, nullptr, 0, f16_data, bytes);
    if (!wres.committed) {
        write_errors_.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[PrefixSpill] Error: failed to persist GDN ckpt %s: %s\n",
                     p.c_str(), wres.error.c_str());
        std::lock_guard<std::mutex> lk(mtx_);
        last_error_ = wres.error;
        return false;
    }
    if (!wres.dir_synced) {
        write_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<UnlinkItem> manifests;
    std::vector<UnlinkItem> files;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!wres.dir_synced) last_error_ = wres.error;
        auto it = gdn_files_.find(p);
        if (it == gdn_files_.end()) {
            gdn_files_[p] = bytes;
            total_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            collect_trim_locked(static_cast<uint64_t>(max_bytes_), /*use_headroom=*/true, manifests, files);
        }
    }
    if (!manifests.empty() || !files.empty()) {
        execute_unlinks(manifests, files);
    }
    return true;
}

bool PrefixDiskSpill::read_gdn_ckpt(Hash128 root_hash, int pos, void* dst_f16, size_t bytes) {
    if (!enabled() || !dst_f16 || bytes == 0) return false;
    const std::string p = gdn_path(root_hash, pos);
    int fd = spill_open(p, O_RDONLY);
    if (fd < 0) return false;
    bool ok = pread_all_fd(fd, dst_f16, bytes, 0);
    ::close(fd);
    return ok;
}

void PrefixDiskSpill::prune_gdn_ckpts_for_prefix(Hash128 root_hash) {
    if (!enabled()) return;
    const std::string prefix = gdn_dir_ + "/" + hex128(root_hash) + "_";
    std::vector<UnlinkItem> files;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = gdn_files_.begin(); it != gdn_files_.end(); ) {
            if (it->first.compare(0, prefix.size(), prefix) == 0) {
                files.push_back(UnlinkItem{it->first, {}, it->second, false, false, false, {}, {}, {}, 0});
                uint64_t sz = it->second;
                uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                it = gdn_files_.erase(it);
            } else {
                ++it;
            }
        }
    }
    execute_unlinks({}, files);
}

size_t PrefixDiskSpill::num_kv_entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return kv_index_.size();
}

size_t PrefixDiskSpill::num_state_entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return st_index_.size();
}

} // namespace hf
