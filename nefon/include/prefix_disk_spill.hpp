#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "prefix_hash.hpp"
#include "nefon/nemochonk_w146_d_rans_kahan_whittle.hpp"

namespace hf {

// L3 Cold Disk Spillover for PrefixRingCache (NVMe + OS Page Cache).
//
// Evicted protected KV chunks and recurrent states are written asynchronously by a
// single background thread using temp-file + atomic rename, with a byte-bounded
// deferred write-through queue (default 256 MiB, shared_ptr zero-copy) and one
// syncfs() per burst on Linux.
//
// Design D: atomic whole-session manifests under <dir>/sessions/<leaf>.sess track
// refcounts across shared blocks (e.g. system prompts). When over budget, trim()
// deletes orphans first and then whole non-in_use sessions oldest-first (unified
// across all models/KV formats in the cache dir) in O(N log N) with 10% headroom,
// performing all filesystem unlink() calls outside the lock.
class PrefixDiskSpill {
public:
    static constexpr uint32_t KV_MAGIC      = 0x4E464B56u; // "NFKV"
    static constexpr uint32_t STATE_MAGIC   = 0x4E465354u; // "NFST"
    static constexpr uint32_t SESSION_MAGIC = 0x4E465345u; // "NFSE"
    static constexpr uint32_t FORMAT_VER          = 2u;
    static constexpr uint32_t FORMAT_VER_ZSTD     = 3u;
    static constexpr uint32_t SESSION_VER         = 1u;
    static constexpr uint32_t COMP_ENVELOPE_MAGIC = 0x4E465A54u; // "NFZT"
    static constexpr size_t   COMP_ENVELOPE_BYTES = 32u;
    static constexpr int      DEFAULT_ZSTD_LEVEL  = 1;
    static constexpr int64_t  DEFAULT_STALE_MAX_AGE_HOURS = 48;
    static constexpr uint32_t KV_LAYOUT_SHIFT = 1u;

    enum class CompCodec : uint8_t {
        Raw  = 0u, // trailing zero elision only
        Zstd = 1u, // trailing zero elision + dynamic libzstd.so.1
    };
    // Full 31-bit tag mask in bits [31:1] of flags (bit 0 = has_exact_mask) so
    // NemoChonk K4V2 (0x4200), MTP (0x10000), and INT4-idx (0x20000) tags are never truncated.
    static constexpr uint32_t KV_LAYOUT_MASK  = 0x7FFFFFFFu;
    static constexpr int      MAX_HDR_TILES = 256;
    static constexpr size_t   DEFAULT_MAX_PENDING_BYTES = 256ULL << 20; // 256 MiB

    struct KvDiskMeta {
        Hash128  parent_hash{};
        int      prefix_tokens = 0;
        uint64_t exact_mask[8] = {
            ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL
        };
        uint64_t last_epoch = 0;
        uint64_t file_bytes = 0;
        bool     has_exact_mask = false;
    };

    struct StateDiskMeta {
        Hash128  parent_hash{};
        int      prefix_tokens = 0;
        int      comp_start = 0;
        int      comp_end = 0;
        int      n_tiles = 0;
        int      tiles[MAX_HDR_TILES] = {};
        int64_t  ple_last_ids[2] = {248044, 248044};
        bool     kv_has_exact_mask = false;
        uint64_t last_epoch = 0;
        uint64_t file_bytes = 0;
    };

    struct TrimPreview {
        uint64_t used_bytes = 0;
        uint64_t limit_bytes = 0;
        size_t   session_count = 0;
        int64_t  oldest_unix = 0;
        size_t   would_delete_sessions = 0;
        uint64_t would_free_bytes = 0;
    };

    struct StaleFpPruneResult {
        size_t   dirs_scanned = 0;
        size_t   dirs_pruned = 0;
        uint64_t bytes_reclaimed = 0;
    };

    PrefixDiskSpill() = default;
    ~PrefixDiskSpill();

    PrefixDiskSpill(const PrefixDiskSpill&) = delete;
    PrefixDiskSpill& operator=(const PrefixDiskSpill&) = delete;

    // Initialize L3 directory and scan existing headers + session manifests + settings.json.
    // Returns true if enabled.
    bool init(const std::string& dir, size_t max_bytes, size_t kv_payload_bytes, size_t state_payload_bytes,
              uint32_t kv_layout_tag = 0, uint64_t model_fp = 0, bool scan_siblings = false);
    void release();
    // Blocks until all queued writes finish (draining even if deferred). Returns true if enabled,
    // not stopped, and no write/directory-sync errors occurred since the previous flush().
    bool flush();
    void clear();

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    bool zstd_enabled() const noexcept { return zstd_enabled_; }
    bool whittle_scheduler_enabled() const noexcept { return whittle_enabled_; }
    bool fast_init_enabled() const noexcept { return fast_init_; }
    bool skip_sibling_scan() const noexcept { return skip_sibling_scan_; }
    uint64_t model_fp() const noexcept { return model_fp_; }
    const std::string& dir() const { return dir_; }
    double session_whittle_index(Hash128 leaf, double now_s = 0.0) const;

    // Wait for any background sibling scan started by NEFON_SPILL_ASYNC_SIBLING_SCAN=1.
    void wait_background_tasks();

    // Fast deterministic 64-bit payload checksum (zero external deps, identical layout on MSVC & GCC).
    static uint64_t compute_payload_checksum(const void* data, size_t bytes) noexcept;

    // R10-3 lossless payload compression (zero-link dlopen("libzstd.so.1") + trailing-zero elision).
    static bool spill_zstd_available() noexcept;
    // Encodes payload into a 32-byte COMP_ENVELOPE_MAGIC envelope + compressed/zero-stripped body.
    // Returns true if encoded bytes are strictly smaller than payload_bytes (or force_envelope is true).
    static bool compress_payload(const void* data, size_t payload_bytes,
                                 std::vector<uint8_t>& out_blob,
                                 int zstd_level = DEFAULT_ZSTD_LEVEL,
                                 bool allow_zstd = true,
                                 bool force_envelope = false);
    // Decodes a 32-byte-enveloped payload back to exact expected_raw_bytes with full integrity checks.
    static bool decompress_payload(const void* blob, size_t blob_bytes,
                                   void* dst_payload, size_t expected_raw_bytes,
                                   CompCodec* out_codec = nullptr);

    // Non-blocking async spill of a KV chunk or recurrent state.
    // The *_shared overloads retain existing shared_ptr buffers with zero copy.
    bool enqueue_kv(Hash128 hash, const KvDiskMeta& meta, const void* payload, size_t payload_bytes);
    bool enqueue_state(Hash128 hash, const StateDiskMeta& meta, const void* payload, size_t payload_bytes);
    bool enqueue_kv_shared(Hash128 hash, const KvDiskMeta& meta,
                           std::shared_ptr<const std::vector<uint8_t>> payload);
    bool enqueue_state_shared(Hash128 hash, const StateDiskMeta& meta,
                              std::shared_ptr<const std::vector<uint8_t>> payload);

    // Pause/resume background NVMe draining (e.g. defer writes during active prefill, drain after TTFT).
    // Pending entries remain immediately readable via has_*/read_*.
    void set_writes_deferred(bool deferred);
    bool writes_deferred() const noexcept { return writes_deferred_.load(std::memory_order_relaxed); }

    // Design D: whole-session manifests, refcounting, unified trim, preview, and live settings.json.
    bool record_session(Hash128 leaf,
                        const std::vector<Hash128>& blocks,
                        const std::vector<Hash128>& states,
                        int64_t last_used_unix = 0,
                        Hash128 supersede_leaf = {});
    bool touch_session(Hash128 leaf, int64_t last_used_unix = 0);
    void set_session_in_use(Hash128 leaf, bool in_use);
    bool has_session(Hash128 leaf) const;
    size_t num_sessions() const;

    TrimPreview preview_trim(uint64_t new_limit_bytes) const;
    bool set_budget_bytes(uint64_t new_limit_bytes, bool persist = true);
    uint64_t budget_bytes() const noexcept { return max_bytes_atomic_.load(std::memory_order_relaxed); }
    void trim(uint64_t limit_bytes, std::vector<std::string>* out_unlinked = nullptr);

    // R10-3: Prune stale/orphaned non-active 16-hex model_fp sibling directories older than
    // max_age_hours (default: NEFON_SPILL_STALE_MAX_AGE_HOURS or 48h). If keep_max_bytes > 0
    // and total remaining bytes still exceed keep_max_bytes, prunes additional unlocked sibling
    // directories oldest-first. NEVER touches the active dir_ or locked sibling directories.
    StaleFpPruneResult prune_stale_sibling_fps(uint64_t keep_max_bytes = 0,
                                               int64_t max_age_hours = -1,
                                               int64_t now_unix_override = 0);

    // Index queries (metadata only, no disk I/O).
    bool has_kv(Hash128 hash, KvDiskMeta* out_meta = nullptr) const;
    bool has_state(Hash128 hash, StateDiskMeta* out_meta = nullptr) const;

    // Synchronous read directly into a buffer (checks pending queue first).
    bool read_kv(Hash128 hash, void* dst_payload, size_t payload_bytes, KvDiskMeta* out_meta = nullptr);
    bool read_state(Hash128 hash, void* dst_payload, size_t payload_bytes, StateDiskMeta* out_meta = nullptr);

    // Per-prefix PHOTON-DSA FP16 GDN checkpoints on L3 disk (keeps 200K+ heap usage ~0).
    bool write_gdn_ckpt(Hash128 root_hash, int pos, const void* f16_data, size_t bytes);
    bool read_gdn_ckpt(Hash128 root_hash, int pos, void* dst_f16, size_t bytes);
    void prune_gdn_ckpts_for_prefix(Hash128 root_hash);

    // Telemetry
    size_t num_kv_entries() const;
    size_t num_state_entries() const;
    uint64_t total_bytes() const { return total_bytes_.load(std::memory_order_relaxed); }
    uint64_t l3_kv_hits() const { return l3_kv_hits_.load(std::memory_order_relaxed); }
    uint64_t l3_state_hits() const { return l3_state_hits_.load(std::memory_order_relaxed); }
    uint64_t l3_spills() const { return l3_spills_.load(std::memory_order_relaxed); }
    uint64_t whittle_evictions() const noexcept { return whittle_evictions_.load(std::memory_order_relaxed); }
    uint64_t lru_evictions() const noexcept { return lru_evictions_.load(std::memory_order_relaxed); }
    uint64_t write_errors() const noexcept { return write_errors_.load(std::memory_order_relaxed); }
    bool last_write_ok() const noexcept { return !last_write_failed_.load(std::memory_order_relaxed); }
    std::string last_error() const;

private:
    friend struct PrefixDiskSpillTestAccess;

    struct DiskKvHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t parent_hi;
        uint64_t parent_lo;
        int32_t  prefix_tokens;
        uint32_t flags;
        uint64_t exact_mask[8];
        uint64_t payload_bytes;
        uint64_t payload_checksum;
        uint64_t model_fp;
    };

    struct DiskStateHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t parent_hi;
        uint64_t parent_lo;
        int32_t  prefix_tokens;
        int32_t  comp_start;
        int32_t  comp_end;
        int32_t  n_tiles;
        uint32_t flags;
        uint32_t reserved;
        int64_t  ple_last_ids[2];
        uint64_t payload_bytes;
        uint64_t payload_checksum;
        uint64_t model_fp;
        int32_t  tiles[MAX_HDR_TILES];
    };

    struct DiskSessionHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t leaf_hi;
        uint64_t leaf_lo;
        int64_t  last_used_unix;
        uint64_t model_fp;
        uint32_t kv_layout_tag;
        uint32_t n_blocks;
        uint32_t n_states;
        uint32_t reserved;
        uint64_t payload_checksum;
    };

    struct SessionRecord {
        Hash128 leaf{};
        std::string manifest_path;
        std::string sib_lock_path; // non-empty for manifests discovered in sibling 16-hex fp dirs
        int64_t last_used_unix = 0;
        uint64_t seq = 0;
        uint64_t model_fp = 0;
        uint32_t kv_layout_tag = 0;
        std::vector<Hash128> blocks;
        std::vector<Hash128> states;
        bool is_foreign = false;
        bool in_use = false;
    };

    struct ForeignFile {
        std::string path;
        std::string sib_lock_path; // non-empty for files discovered in sibling 16-hex fp dirs
        Hash128 hash{};
        bool is_state = false;
        uint64_t file_bytes = 0;
        int64_t mtime_sec = 0;
    };

    struct UnlinkItem {
        std::string path;
        std::string sib_lock_path;
        uint64_t file_bytes = 0;
        bool is_manifest = false;
        bool is_foreign = false;
        bool is_state = false;
        Hash128 hash{};
        KvDiskMeta kv_meta{};
        StateDiskMeta st_meta{};
        int64_t mtime_sec = 0;
    };

    struct PendingWrite {
        bool is_state = false;
        Hash128 hash{};
        KvDiskMeta kv_meta{};
        StateDiskMeta st_meta{};
        std::vector<uint8_t> payload;
        std::shared_ptr<const std::vector<uint8_t>> shared_payload;

        const uint8_t* data_ptr() const noexcept {
            return shared_payload ? shared_payload->data() : payload.data();
        }
        size_t data_size() const noexcept {
            return shared_payload ? shared_payload->size() : payload.size();
        }
    };

    std::string kv_path(Hash128 h) const;
    std::string state_path(Hash128 h) const;
    std::string gdn_path(Hash128 root_h, int pos) const;
    std::string session_path(Hash128 leaf) const;
    std::string settings_path() const;
    bool enqueue_impl(bool is_state, Hash128 hash,
                      const KvDiskMeta* kv_meta, const StateDiskMeta* st_meta,
                      const void* raw_payload, size_t payload_bytes,
                      std::shared_ptr<const std::vector<uint8_t>> shared_payload);
    void writer_loop();
    void write_one(const PendingWrite& pw);
    bool try_handle_bad_kv_locked(Hash128 hash, const std::string& path, uint64_t read_gen, bool unlink_file);
    bool try_handle_bad_state_locked(Hash128 hash, const std::string& path, uint64_t read_gen, bool unlink_file);
    bool has_pending_locked(bool is_state, Hash128 hash) const noexcept;
    void add_session_refs_locked(const SessionRecord& s);
    void sub_session_refs_locked(const SessionRecord& s);
    bool write_session_manifest(const SessionRecord& s);
    bool load_settings_limit(uint64_t& out_limit_bytes) const;
    bool save_settings_limit(uint64_t limit_bytes) const;
    void collect_trim_locked(uint64_t limit_bytes,
                             bool use_headroom,
                             std::vector<UnlinkItem>& out_manifests,
                             std::vector<UnlinkItem>& out_files);
    void execute_unlinks(const std::vector<UnlinkItem>& manifests,
                         const std::vector<UnlinkItem>& files,
                         std::vector<std::string>* out_unlinked = nullptr);
    void enforce_disk_budget_locked();
    void scan_existing();
    void scan_sessions_from_dir_locked(const std::string& sess_dir, const std::string& sib_lock_path);
    void scan_sessions_locked();
    void scan_sibling_fp_dirs();
    void scan_sibling_fp_dirs_async_worker();
    StaleFpPruneResult prune_stale_sibling_fps_impl(uint64_t keep_max_bytes,
                                                    int64_t max_age_hours,
                                                    int64_t now_unix_override,
                                                    bool require_enabled);
    void remove_foreign_file_locked(const std::string& path);
    void release_lock() noexcept;

    // Opt-in Wave-147-A wiring of W146-D V20-C1 Whittle-Index eviction (default OFF -> legacy LRU).
    static constexpr size_t WHITTLE_CACHE_CAP = 1024u;
    static constexpr size_t WHITTLE_QUEUE_CAP = 64u;
    static uint64_t whittle_session_key(Hash128 leaf) noexcept;
    void whittle_stats_for_session_locked(const SessionRecord& s,
                                          uint32_t& out_tok_len,
                                          uint64_t& out_byte_size,
                                          double& out_shared_bonus) const noexcept;
    double whittle_score_for_session_locked(const SessionRecord& s, double now_s) const noexcept;
    void whittle_sync_session_locked(const SessionRecord& s, double now_s, bool is_touch);

    std::atomic<bool> enabled_{false};
    std::atomic<bool> writes_deferred_{false};
    std::atomic<bool> bg_stop_{false};
    bool scan_siblings_ = false;
    bool fast_init_ = false;
    bool skip_sibling_scan_ = false;
    bool async_sibling_scan_ = false;
    bool zstd_enabled_ = false;
    bool whittle_enabled_ = false;
    int  zstd_level_ = DEFAULT_ZSTD_LEVEL;
    size_t scan_threads_ = 1;
    std::thread sibling_thread_;
    std::string dir_;
    std::string kv_dir_;
    std::string st_dir_;
    std::string gdn_dir_;
    std::string sessions_dir_;
    size_t max_bytes_ = 0;
    std::atomic<uint64_t> max_bytes_atomic_{0};
    uint32_t kv_layout_tag_ = 0;
    uint64_t model_fp_ = 0;
    size_t kv_payload_bytes_ = 0;
    size_t state_payload_bytes_ = 0;
    size_t max_pending_bytes_ = DEFAULT_MAX_PENDING_BYTES;
    int lock_fd_ = -1;
    void* lock_handle_ = nullptr;

    mutable std::mutex mtx_;
    std::mutex bg_join_mtx_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::condition_variable cv_space_;
    bool stop_ = false;
    bool writer_busy_ = false;
    bool flush_requested_ = false;
    size_t enqueuer_waiting_ = 0;
    std::thread writer_;

    static constexpr size_t MAX_PENDING_WRITES = 6;
    std::deque<PendingWrite> pending_;
    size_t pending_bytes_ = 0;

    std::unordered_map<Hash128, KvDiskMeta, Hash128Hasher> kv_index_;
    std::unordered_map<Hash128, StateDiskMeta, Hash128Hasher> st_index_;
    std::unordered_map<Hash128, uint64_t, Hash128Hasher> kv_gen_;
    std::unordered_map<Hash128, uint64_t, Hash128Hasher> st_gen_;
    std::unordered_map<Hash128, uint32_t, Hash128Hasher> kv_refs_;
    std::unordered_map<Hash128, uint32_t, Hash128Hasher> st_refs_;
    std::unordered_map<Hash128, SessionRecord, Hash128Hasher> sessions_;
    uint64_t next_session_seq_ = 1;
    uint64_t next_gen_ = 1;
    std::unordered_map<std::string, uint64_t> gdn_files_; // path -> size
    std::vector<ForeignFile> foreign_files_; // other model_fp / layout files counted in budget (A4)
    std::unordered_map<Hash128, size_t, Hash128Hasher> foreign_kv_idx_;
    std::unordered_map<Hash128, size_t, Hash128Hasher> foreign_st_idx_;
    uint64_t foreign_bytes_ = 0; // guarded by mtx_
    uint64_t errors_at_last_flush_ = 0; // guarded by mtx_ (P2-11)

    uint64_t epoch_ = 0;
    uint64_t protect_epoch_ = 0;
    std::atomic<uint64_t> total_bytes_{0};
    std::atomic<uint64_t> l3_kv_hits_{0};
    std::atomic<uint64_t> l3_state_hits_{0};
    std::atomic<uint64_t> l3_spills_{0};
    std::atomic<uint64_t> whittle_evictions_{0};
    std::atomic<uint64_t> lru_evictions_{0};
    std::atomic<uint64_t> write_errors_{0};
    std::atomic<bool> last_write_failed_{false};
    std::string last_error_; // guarded by mtx_
    std::unique_ptr<nemochonk::w146d::WhittlePrefixScheduler<WHITTLE_CACHE_CAP, WHITTLE_QUEUE_CAP>> whittle_sched_; // guarded by mtx_; null when OFF
};

} // namespace hf
