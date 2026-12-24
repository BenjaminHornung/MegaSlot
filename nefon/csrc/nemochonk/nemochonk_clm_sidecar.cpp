#include "nemochonk_clm_sidecar.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {

namespace {

std::atomic<uint64_t> g_clm_tmp_seq{0};

std::string make_unique_tmp_path(const std::string& path) {
#if defined(_WIN32)
    const unsigned long long pid = static_cast<unsigned long long>(_getpid());
#else
    const unsigned long long pid = static_cast<unsigned long long>(::getpid());
#endif
    const uint64_t seq = g_clm_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    return path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
}

int clm_open_write_excl(const std::string& path) {
#if defined(_WIN32)
    return _open(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
#endif
}

int clm_open_read(const std::string& path) {
#if defined(_WIN32)
    return _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    return ::open(path.c_str(), O_RDONLY);
#endif
}

bool clm_write_all(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
#if defined(_WIN32)
        const unsigned chunk = static_cast<unsigned>(std::min<size_t>(len - done, 1u << 30));
        const int n = _write(fd, p + done, chunk);
#else
        const ssize_t n = ::write(fd, p + done, len - done);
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

bool clm_read_all(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
#if defined(_WIN32)
        const unsigned chunk = static_cast<unsigned>(std::min<size_t>(len - done, 1u << 30));
        const int n = _read(fd, p + done, chunk);
#else
        const ssize_t n = ::read(fd, p + done, len - done);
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

bool clm_fsync(int fd) {
#if defined(_WIN32)
    return _commit(fd) == 0;
#else
    return ::fsync(fd) == 0;
#endif
}

int clm_close(int fd) {
#if defined(_WIN32)
    return _close(fd);
#else
    return ::close(fd);
#endif
}

void clm_unlink(const std::string& path) {
#if defined(_WIN32)
    _unlink(path.c_str());
#else
    ::unlink(path.c_str());
#endif
}

bool clm_atomic_rename(const std::string& from, const std::string& to) {
#if defined(_WIN32)
    return ::MoveFileExA(from.c_str(), to.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    if (::rename(from.c_str(), to.c_str()) != 0) {
        return false;
    }
    const std::filesystem::path parent = std::filesystem::path(to).parent_path();
    const std::string dir_str = parent.empty() ? std::string(".") : parent.string();
    const int dir_fd = ::open(dir_str.c_str(), O_RDONLY | O_DIRECTORY);
    if (dir_fd >= 0) {
        (void)::fsync(dir_fd);
        (void)::close(dir_fd);
    }
    return true;
#endif
}

bool validate_header_basic(const ClmHeader& hdr, uint64_t file_size, std::string* err_out) {
    if (file_size < sizeof(ClmHeader)) {
        if (err_out) *err_out = "CLM file smaller than 64-byte header";
        return false;
    }
    if (std::memcmp(hdr.magic, kClmMagic, sizeof(kClmMagic)) != 0) {
        if (err_out) *err_out = "CLM magic mismatch";
        return false;
    }
    if (hdr.version != kClmFormatVersion) {
        if (err_out) *err_out = "Unsupported CLM format version";
        return false;
    }
    const uint64_t max_records = (std::numeric_limits<uint64_t>::max() - sizeof(ClmHeader)) / sizeof(ClmRecord);
    if (hdr.num_records > max_records) {
        if (err_out) *err_out = "CLM record count overflows file size";
        return false;
    }
    const uint64_t expected_size = sizeof(ClmHeader) + hdr.num_records * sizeof(ClmRecord);
    if (file_size != expected_size) {
        if (err_out) *err_out = "CLM file size does not match header record count";
        return false;
    }
    return true;
}

// Halves both counters before incrementing at UINT16_MAX so success ratio
// and Wilson LCB never drift toward 1.0 under sustained traffic.
void inc_pair_halving(uint16_t& trials, uint16_t& successes, bool success) noexcept {
    if (successes > trials) {
        successes = trials;
    }
    if (trials == std::numeric_limits<uint16_t>::max()) {
        trials = static_cast<uint16_t>(trials >> 1);
        successes = static_cast<uint16_t>(successes >> 1);
    }
    ++trials;
    if (success && successes < trials) {
        ++successes;
    }
}

bool clm_token_valid(int32_t tok, uint32_t vocab_size) noexcept {
    if (tok < 0) return false;
    if (vocab_size > 0 && static_cast<uint32_t>(tok) >= vocab_size) return false;
    return true;
}

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
}

bool clm_env_truthy(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    return (std::strcmp(v, "1") == 0 ||
            std::strcmp(v, "true") == 0 ||
            std::strcmp(v, "TRUE") == 0 ||
            std::strcmp(v, "yes") == 0 ||
            std::strcmp(v, "YES") == 0 ||
            std::strcmp(v, "on") == 0 ||
            std::strcmp(v, "ON") == 0);
}

#if defined(_WIN32)
void clm_prefetch_sequential(const void* addr, size_t len) noexcept {
    if (!addr || len == 0) return;
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, void*, ULONG);
    static PrefetchFn fn = reinterpret_cast<PrefetchFn>(
        ::GetProcAddress(::GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (!fn) return;
    struct MemRange {
        PVOID VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    MemRange range{const_cast<void*>(addr), len};
    (void)fn(::GetCurrentProcess(), 1, &range, 0);
}
#endif

// Bit-exact 8-way unrolled FNV-1a 64-bit checksum fused with tag64 sortedness check
// so cold Tier-2 attach traverses the mapped file in ONE sequential DRAM pass instead of two.
uint64_t clm_compute_checksum_and_sorted(
    const ClmHeader& hdr,
    const ClmRecord* recs,
    size_t count,
    bool& out_sorted) noexcept
{
    constexpr uint64_t kFnvPrime = 0x100000001B3ULL;
    uint64_t h = 0xCBF29CE484222325ULL;
    const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
    for (size_t i = 0; i < offsetof(ClmHeader, checksum_fnv64); ++i) {
        h ^= static_cast<uint64_t>(hp[i]);
        h *= kFnvPrime;
    }

    bool sorted = true;
    uint64_t prev_tag = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t cur_tag = recs[i].tag64;
        if (i > 0 && prev_tag > cur_tag) {
            sorted = false;
        }
        prev_tag = cur_tag;

        const auto* p = reinterpret_cast<const uint8_t*>(&recs[i]);
        for (size_t b = 0; b < sizeof(ClmRecord); b += 8) {
            h ^= static_cast<uint64_t>(p[b + 0]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 1]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 2]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 3]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 4]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 5]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 6]); h *= kFnvPrime;
            h ^= static_cast<uint64_t>(p[b + 7]); h *= kFnvPrime;
        }
    }
    out_sorted = sorted;
    return h;
}

bool clm_check_boundary_and_sample_sorted(const ClmRecord* recs, size_t count) noexcept {
    if (count <= 1) return true;
    if (recs[0].tag64 > recs[count - 1].tag64) return false;

    const size_t head_n = std::min<size_t>(count, 64);
    for (size_t i = 1; i < head_n; ++i) {
        if (recs[i - 1].tag64 > recs[i].tag64) return false;
    }

    const size_t tail_start = (count > 64) ? (count - 64) : 0;
    for (size_t i = tail_start + 1; i < count; ++i) {
        if (recs[i - 1].tag64 > recs[i].tag64) return false;
    }

    constexpr size_t kSamples = 64;
    if (count > kSamples * 2) {
        uint64_t prev = recs[0].tag64;
        for (size_t s = 1; s < kSamples; ++s) {
            const size_t idx = (s * (count - 1)) / kSamples;
            const uint64_t cur = recs[idx].tag64;
            if (prev > cur) return false;
            prev = cur;
        }
        if (prev > recs[count - 1].tag64) return false;
    }
    return true;
}

bool write_sorted_records_atomic(
    const std::string& path,
    std::vector<ClmRecord>& sorted_records,
    uint32_t vocab_size,
    uint64_t model_hash64,
    std::string* err_out)
{
    if (path.empty()) {
        set_err(err_out, "Empty CLM output path");
        return false;
    }

    const std::filesystem::path fs_path(path);
    const std::filesystem::path parent = fs_path.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }

    ClmHeader hdr{};
    std::memcpy(hdr.magic, kClmMagic, sizeof(kClmMagic));
    hdr.version = kClmFormatVersion;
    hdr.vocab_size = vocab_size;
    hdr.num_records = static_cast<uint64_t>(sorted_records.size());
    hdr.model_hash64 = model_hash64;

    const size_t payload_bytes = sorted_records.size() * sizeof(ClmRecord);
    hdr.checksum_fnv64 = clm_compute_checksum(hdr, sorted_records.data(), payload_bytes);

    std::string tmp_path;
    int fd = -1;
    for (int attempt = 0; attempt < 8; ++attempt) {
        tmp_path = make_unique_tmp_path(path);
        fd = clm_open_write_excl(tmp_path);
        if (fd >= 0 || errno != EEXIST) {
            break;
        }
    }
    if (fd < 0) {
        set_err(err_out, "Failed to create unique temporary CLM file: " + tmp_path);
        return false;
    }

    bool ok = clm_write_all(fd, &hdr, sizeof(hdr));
    if (ok && payload_bytes > 0) {
        ok = clm_write_all(fd, sorted_records.data(), payload_bytes);
    }
    if (ok) {
        ok = clm_fsync(fd);
    }
    if (clm_close(fd) != 0) {
        ok = false;
    }

    if (!ok) {
        clm_unlink(tmp_path);
        set_err(err_out, "Failed to write/flush temporary CLM file: " + tmp_path);
        return false;
    }

    if (!clm_atomic_rename(tmp_path, path)) {
        clm_unlink(tmp_path);
        set_err(err_out, "Failed to atomically rename temporary CLM file to: " + path);
        return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// ClmControlDenylist
// ---------------------------------------------------------------------------

ClmControlDenylist::ClmControlDenylist(std::initializer_list<int32_t> tokens) {
    tokens_.assign(tokens.begin(), tokens.end());
    std::sort(tokens_.begin(), tokens_.end());
    tokens_.erase(std::unique(tokens_.begin(), tokens_.end()), tokens_.end());
}

void ClmControlDenylist::add(int32_t token_id) {
    const auto it = std::lower_bound(tokens_.begin(), tokens_.end(), token_id);
    if (it == tokens_.end() || *it != token_id) {
        tokens_.insert(it, token_id);
    }
}

bool ClmControlDenylist::contains(int32_t token_id) const noexcept {
    return std::binary_search(tokens_.begin(), tokens_.end(), token_id);
}

// ---------------------------------------------------------------------------
// ColdTierMapping (platform-specific read-only mmap wrapper)
// ---------------------------------------------------------------------------

struct ClmSidecar::ColdTierMapping {
#if defined(_WIN32)
    hf::win::FileMap win_map{};
#else
    void* addr = nullptr;
    size_t map_size = 0;
#endif
    const ClmRecord* records = nullptr;
    size_t count = 0;
    uint32_t vocab_size = 0;
    uint64_t model_hash64 = 0;

    ~ColdTierMapping() {
        release();
    }

    void release() noexcept {
#if defined(_WIN32)
        hf::win::unmap_file(win_map);
#else
        if (addr && map_size > 0) {
            ::munmap(addr, map_size);
        }
        addr = nullptr;
        map_size = 0;
#endif
        records = nullptr;
        count = 0;
        vocab_size = 0;
        model_hash64 = 0;
    }
};

// ---------------------------------------------------------------------------
// ClmSidecar Helpers
// ---------------------------------------------------------------------------

size_t ClmSidecar::next_power_of_two(size_t n) noexcept {
    if (n <= 64) return 64;
    size_t p = 64;
    while (p < n) {
        if (p > (std::numeric_limits<size_t>::max() >> 1)) {
            return p;
        }
        p <<= 1;
    }
    return p;
}

uint32_t ClmSidecar::eviction_score(const ClmRecord& rec) noexcept {
    uint32_t score = static_cast<uint32_t>(rec.clm_fires) * 4u +
                     static_cast<uint32_t>(rec.spec_accepts) * 2u +
                     static_cast<uint32_t>(rec.spec_hits);
    if ((rec.flags & kClmFlagVerifiedRecipe) != 0) {
        score |= (1u << 31);
    }
    return score;
}

bool ClmSidecar::record_less_for_sort(const ClmRecord& a, const ClmRecord& b) noexcept {
    if (a.tag64 != b.tag64) return a.tag64 < b.tag64;
    if (a.scope_id != b.scope_id) return a.scope_id < b.scope_id;
    if (a.suffix_len != b.suffix_len) return a.suffix_len < b.suffix_len;
    for (size_t i = 0; i < kClmExactTailLen; ++i) {
        if (a.exact_tail[i] != b.exact_tail[i]) return a.exact_tail[i] < b.exact_tail[i];
    }
    return false;
}

ClmSidecar::ClmSidecar(const ClmConfig& cfg)
    : cfg_(cfg), vocab_size_(cfg.vocab_size), model_hash64_(cfg.model_hash64)
{
    cfg_.max_capacity = next_power_of_two(std::max<size_t>(cfg_.max_capacity, 64));
    cfg_.initial_capacity = next_power_of_two(std::min(cfg_.initial_capacity, cfg_.max_capacity));
    cfg_.max_load_factor = std::clamp(cfg_.max_load_factor, 0.25f, 0.85f);
    tier1_.resize(cfg_.initial_capacity);
}

ClmSidecar::~ClmSidecar() = default;

int64_t ClmSidecar::find_tier1_index_locked(
    uint64_t tag64,
    const uint32_t tail[kClmExactTailLen],
    uint8_t suffix_len,
    uint8_t scope_id) const noexcept
{
    const size_t cap = tier1_.size();
    if (cap == 0) return -1;
    const size_t mask = cap - 1;
    size_t idx = static_cast<size_t>(tag64) & mask;
    for (size_t probe = 0; probe < cap; ++probe) {
        const ClmRecord& rec = tier1_[idx];
        if (rec.suffix_len == 0) {
            return -1;
        }
        if (clm_record_matches_key(rec, tag64, tail, suffix_len, scope_id)) {
            return static_cast<int64_t>(idx);
        }
        idx = (idx + 1) & mask;
    }
    return -1;
}

const ClmRecord* ClmSidecar::find_tier2_locked(
    uint64_t tag64,
    const uint32_t tail[kClmExactTailLen],
    uint8_t suffix_len,
    uint8_t scope_id) const noexcept
{
    if (!cold_ || !cold_->records || cold_->count == 0) {
        return nullptr;
    }
    const ClmRecord* begin = cold_->records;
    const ClmRecord* end = cold_->records + cold_->count;
    const ClmRecord* it = std::lower_bound(
        begin, end, tag64,
        [](const ClmRecord& rec, uint64_t key) noexcept { return rec.tag64 < key; });

    while (it != end && it->tag64 == tag64) {
        if (clm_record_matches_key(*it, tag64, tail, suffix_len, scope_id)) {
            return it;
        }
        ++it;
    }
    return nullptr;
}

bool ClmSidecar::needs_rehash_locked() const noexcept {
    const size_t cap = tier1_.size();
    if (cap == 0) return true;
    const double next_load = static_cast<double>(tier1_count_ + 1) / static_cast<double>(cap);
    return next_load > static_cast<double>(cfg_.max_load_factor);
}

void ClmSidecar::rehash_locked(size_t new_capacity) {
    new_capacity = next_power_of_two(std::min(new_capacity, cfg_.max_capacity));
    std::vector<ClmRecord> next(new_capacity);
    const size_t mask = new_capacity - 1;
    size_t count = 0;

    for (const ClmRecord& rec : tier1_) {
        if (rec.suffix_len == 0) continue;
        size_t idx = static_cast<size_t>(rec.tag64) & mask;
        while (next[idx].suffix_len != 0) {
            idx = (idx + 1) & mask;
        }
        next[idx] = rec;
        ++count;
    }

    tier1_.swap(next);
    tier1_count_ = count;
}

ClmRecord* ClmSidecar::acquire_slot_for_key_locked(
    uint64_t tag64,
    const uint32_t tail[kClmExactTailLen],
    uint8_t suffix_len,
    uint8_t scope_id,
    bool& out_existed)
{
    out_existed = false;
    const int64_t existing = find_tier1_index_locked(tag64, tail, suffix_len, scope_id);
    if (existing >= 0) {
        out_existed = true;
        return &tier1_[static_cast<size_t>(existing)];
    }

    if (needs_rehash_locked() && tier1_.size() < cfg_.max_capacity) {
        const size_t doubled = tier1_.size() <= (std::numeric_limits<size_t>::max() >> 1)
                                   ? tier1_.size() * 2
                                   : cfg_.max_capacity;
        rehash_locked(doubled);
    }

    const size_t cap = tier1_.size();
    const size_t mask = cap - 1;
    const size_t home = static_cast<size_t>(tag64) & mask;

    // If still below hard load limit, insert into the first empty slot along the chain.
    if (!needs_rehash_locked()) {
        size_t idx = home;
        for (size_t probe = 0; probe < cap; ++probe) {
            if (tier1_[idx].suffix_len == 0) {
                ++tier1_count_;
                tier1_[idx] = ClmRecord{};
                return &tier1_[idx];
            }
            idx = (idx + 1) & mask;
        }
    }

    // Bounded-RAM deterministic eviction: overwrite the lowest-value occupied
    // slot strictly inside this key's own probe chain (zero tombstones, never
    // breaks reachability of any other entry).
    if (tier1_[home].suffix_len == 0) {
        ++tier1_count_;
        tier1_[home] = ClmRecord{};
        return &tier1_[home];
    }

    const size_t window = std::min<size_t>(cap, 32);
    size_t victim = home;
    uint32_t victim_score = eviction_score(tier1_[home]);
    for (size_t probe = 1; probe < window; ++probe) {
        const size_t idx = (home + probe) & mask;
        if (tier1_[idx].suffix_len == 0) {
            break;
        }
        const uint32_t sc = eviction_score(tier1_[idx]);
        if (sc < victim_score) {
            victim_score = sc;
            victim = idx;
        }
    }

    tier1_[victim] = ClmRecord{};
    return &tier1_[victim];
}

// ---------------------------------------------------------------------------
// Phase A: 100% Lossless Online Suffix-Spec Drafter
// ---------------------------------------------------------------------------

bool ClmSidecar::query_suffix_draft(
    const int32_t* context,
    size_t ctx_len,
    uint8_t scope_id,
    int max_k,
    int32_t* out_draft,
    int& out_len,
    float min_accept_rate,
    size_t* out_matched_len,
    uint8_t* out_matched_scope) const noexcept
{
    out_len = 0;
    if (out_matched_len) *out_matched_len = 0;
    if (out_matched_scope) *out_matched_scope = 0;

    if (!context || !out_draft || max_k <= 0 || ctx_len < kClmSpecMinSuffixLen) {
        return false;
    }

    const int eff_max_k = std::min(max_k, static_cast<int>(kClmMaxSpecLen));
    const size_t max_l = std::min(ctx_len, kClmSpecMaxSuffixLen);

    std::shared_lock<std::shared_mutex> lock(mtx_);

    for (size_t len = max_l; len >= kClmSpecMinSuffixLen; --len) {
        const int32_t* suffix = context + (ctx_len - len);
        uint32_t tail[kClmExactTailLen]{};
        fill_clm_exact_tail(suffix, len, tail);

        const uint8_t scopes[2] = {scope_id, 0};
        const int n_scopes = (scope_id != 0) ? 2 : 1;

        for (int s = 0; s < n_scopes; ++s) {
            const uint8_t sid = scopes[s];
            const uint64_t tag = compute_clm_tag64(sid, suffix, len);

            const ClmRecord* candidate = nullptr;
            const int64_t t1 = find_tier1_index_locked(tag, tail, static_cast<uint8_t>(len), sid);
            if (t1 >= 0) {
                const ClmRecord& rec = tier1_[static_cast<size_t>(t1)];
                if ((rec.flags & kClmFlagSpec) != 0) {
                    // Tier-1 spec record shadows Tier-2 so rejections persist.
                    candidate = &rec;
                }
            }
            if (!candidate) {
                const ClmRecord* t2 = find_tier2_locked(tag, tail, static_cast<uint8_t>(len), sid);
                if (t2 && (t2->flags & kClmFlagSpec) != 0) {
                    candidate = t2;
                }
            }

            if (!candidate || candidate->spec_len == 0) {
                continue;
            }

            // Adaptive acceptance gate: skip stale continuations to save verify bandwidth.
            if (candidate->spec_hits >= 4) {
                const float rate = static_cast<float>(candidate->spec_accepts) /
                                   static_cast<float>(candidate->spec_hits);
                if (rate < min_accept_rate) {
                    continue;
                }
            }

            int n_out = std::min(static_cast<int>(candidate->spec_len), eff_max_k);
            if (vocab_size_ > 0) {
                int valid = 0;
                while (valid < n_out && candidate->spec_tokens[valid] < vocab_size_) {
                    ++valid;
                }
                n_out = valid;
            }
            if (n_out == 0) {
                return false;
            }
            for (int i = 0; i < n_out; ++i) {
                out_draft[i] = static_cast<int32_t>(candidate->spec_tokens[i]);
            }
            out_len = n_out;
            if (out_matched_len) *out_matched_len = len;
            if (out_matched_scope) *out_matched_scope = sid;
            return true;
        }
    }

    return false;
}

void ClmSidecar::record_committed_tokens(
    const int32_t* tokens,
    size_t count,
    uint8_t scope_id,
    size_t first_target_idx,
    bool replace)
{
    (void)record_token_sequence(tokens, count, scope_id, first_target_idx, replace, nullptr);
}

size_t ClmSidecar::record_token_sequence(
    const int32_t* tokens,
    size_t count,
    uint8_t scope_id,
    size_t first_target_idx,
    bool replace,
    std::vector<ClmRecordKey>* out_keys)
{
    if (!tokens || count <= kClmSpecMinSuffixLen) {
        return 0;
    }

    static constexpr std::array<size_t, 4> kSuffixLengths = {4, 6, 8, 12};
    size_t replaced = 0;

    std::unique_lock<std::shared_mutex> lock(mtx_);

    const size_t start_pos = std::max(kClmSpecMinSuffixLen, first_target_idx);
    for (size_t pos = start_pos; pos < count; ++pos) {
        size_t cont_len = std::min(kClmMaxSpecLen, count - pos);
        for (size_t j = 0; j < cont_len; ++j) {
            if (!clm_token_valid(tokens[pos + j], vocab_size_)) {
                cont_len = j;
                break;
            }
        }
        if (cont_len == 0) continue;

        for (size_t len : kSuffixLengths) {
            if (pos < len) continue;

            const int32_t* suffix = tokens + (pos - len);
            bool suffix_ok = true;
            for (size_t j = 0; j < len; ++j) {
                if (!clm_token_valid(suffix[j], vocab_size_)) {
                    suffix_ok = false;
                    break;
                }
            }
            if (!suffix_ok) continue;

            const uint64_t tag = compute_clm_tag64(scope_id, suffix, len);
            uint32_t tail[kClmExactTailLen]{};
            fill_clm_exact_tail(suffix, len, tail);

            if (out_keys) {
                ClmRecordKey k;
                k.tag64 = tag;
                std::memcpy(k.exact_tail, tail, sizeof(tail));
                k.suffix_len = static_cast<uint8_t>(len);
                k.scope_id = scope_id;
                out_keys->push_back(k);
            }

            bool existed = false;
            ClmRecord* slot = acquire_slot_for_key_locked(
                tag, tail, static_cast<uint8_t>(len), scope_id, existed);

            if (!existed) {
                const ClmRecord* t2 = find_tier2_locked(
                    tag, tail, static_cast<uint8_t>(len), scope_id);
                if (t2) {
                    *slot = *t2;
                    // Strictly draft-only on replace ingests: never introduce residual flag here.
                    if (replace) {
                        slot->flags = static_cast<uint8_t>(slot->flags & ~kClmFlagResidual);
                    }
                } else {
                    slot->tag64 = tag;
                    std::memcpy(slot->exact_tail, tail, sizeof(tail));
                    slot->suffix_len = static_cast<uint8_t>(len);
                    slot->scope_id = scope_id;
                    slot->target_token = -1;
                }
            } else if ((slot->flags & kClmFlagSpec) == 0) {
                const ClmRecord* t2 = find_tier2_locked(
                    tag, tail, static_cast<uint8_t>(len), scope_id);
                if (t2 && (t2->flags & kClmFlagSpec) != 0) {
                    std::memcpy(slot->spec_tokens, t2->spec_tokens, sizeof(slot->spec_tokens));
                    slot->spec_len = t2->spec_len;
                    slot->spec_hits = t2->spec_hits;
                    slot->spec_accepts = t2->spec_accepts;
                    slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagSpec);
                }
            }

            if ((slot->flags & kClmFlagSpec) == 0 || slot->spec_len == 0) {
                for (size_t j = 0; j < cont_len; ++j) {
                    slot->spec_tokens[j] = static_cast<uint32_t>(tokens[pos + j]);
                }
                for (size_t j = cont_len; j < kClmMaxSpecLen; ++j) {
                    slot->spec_tokens[j] = 0;
                }
                slot->spec_len = static_cast<uint8_t>(cont_len);
                slot->spec_hits = 0;
                slot->spec_accepts = 0;
                slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagSpec);
            } else {
                const size_t common = std::min(static_cast<size_t>(slot->spec_len), cont_len);
                bool prefix_matches = true;
                for (size_t j = 0; j < common; ++j) {
                    if (slot->spec_tokens[j] != static_cast<uint32_t>(tokens[pos + j])) {
                        prefix_matches = false;
                        break;
                    }
                }
                if (prefix_matches) {
                    if (cont_len > slot->spec_len) {
                        for (size_t j = slot->spec_len; j < cont_len; ++j) {
                            slot->spec_tokens[j] = static_cast<uint32_t>(tokens[pos + j]);
                        }
                        slot->spec_len = static_cast<uint8_t>(cont_len);
                    }
                } else {
                    const bool keep_existing = !replace &&
                        slot->spec_accepts >= 2 &&
                        slot->spec_hits >= 4 &&
                        (static_cast<float>(slot->spec_accepts) /
                         static_cast<float>(slot->spec_hits)) >= 0.55f;
                    if (!keep_existing) {
                        for (size_t j = 0; j < cont_len; ++j) {
                            slot->spec_tokens[j] = static_cast<uint32_t>(tokens[pos + j]);
                        }
                        for (size_t j = cont_len; j < kClmMaxSpecLen; ++j) {
                            slot->spec_tokens[j] = 0;
                        }
                        slot->spec_len = static_cast<uint8_t>(cont_len);
                        slot->spec_hits = 0;
                        slot->spec_accepts = 0;
                        ++replaced;
                    }
                }
            }
        }
    }
    return replaced;
}

size_t ClmSidecar::clear_spec_for_keys(const std::vector<ClmRecordKey>& keys) {
    if (keys.empty()) return 0;
    size_t cleared = 0;
    std::unique_lock<std::shared_mutex> lock(mtx_);
    for (const ClmRecordKey& k : keys) {
        if (k.suffix_len < kClmSpecMinSuffixLen || k.suffix_len > kClmSpecMaxSuffixLen) continue;
        const int64_t t1 = find_tier1_index_locked(k.tag64, k.exact_tail, k.suffix_len, k.scope_id);
        if (t1 >= 0) {
            ClmRecord& rec = tier1_[static_cast<size_t>(t1)];
            if (rec.spec_len != 0) {
                // Zero spec_len only; leave suffix_len intact so linear probe chains never break.
                rec.spec_len = 0;
                rec.spec_hits = 0;
                rec.spec_accepts = 0;
                ++cleared;
            }
        }
    }
    return cleared;
}

bool ClmSidecar::record_draft_outcome(
    const int32_t* suffix,
    size_t suffix_len,
    uint8_t scope_id,
    bool accepted)
{
    if (!suffix || suffix_len < kClmMinSuffixLen || suffix_len > kClmMaxSuffixLen) {
        return false;
    }

    const uint64_t tag = compute_clm_tag64(scope_id, suffix, suffix_len);
    uint32_t tail[kClmExactTailLen]{};
    fill_clm_exact_tail(suffix, suffix_len, tail);

    std::unique_lock<std::shared_mutex> lock(mtx_);

    const int64_t t1 = find_tier1_index_locked(
        tag, tail, static_cast<uint8_t>(suffix_len), scope_id);
    if (t1 >= 0) {
        ClmRecord& rec = tier1_[static_cast<size_t>(t1)];
        if ((rec.flags & kClmFlagSpec) == 0) {
            // Merge cold spec record if present before incrementing.
            const ClmRecord* t2 = find_tier2_locked(
                tag, tail, static_cast<uint8_t>(suffix_len), scope_id);
            if (!t2 || (t2->flags & kClmFlagSpec) == 0) {
                return false;
            }
            std::memcpy(rec.spec_tokens, t2->spec_tokens, sizeof(rec.spec_tokens));
            rec.spec_len = t2->spec_len;
            rec.spec_hits = t2->spec_hits;
            rec.spec_accepts = t2->spec_accepts;
            rec.flags = static_cast<uint8_t>(rec.flags | kClmFlagSpec);
        }
        inc_pair_halving(rec.spec_hits, rec.spec_accepts, accepted);
        return true;
    }

    const ClmRecord* t2 = find_tier2_locked(
        tag, tail, static_cast<uint8_t>(suffix_len), scope_id);
    if (!t2 || (t2->flags & kClmFlagSpec) == 0) {
        return false;
    }

    // Copy-on-write promote cold Tier-2 record to Tier-1 so adaptive backoff persists.
    ClmRecord promoted = *t2;
    inc_pair_halving(promoted.spec_hits, promoted.spec_accepts, accepted);
    bool existed = false;
    ClmRecord* slot = acquire_slot_for_key_locked(
        tag, tail, static_cast<uint8_t>(suffix_len), scope_id, existed);
    *slot = promoted;
    return true;
}

// ---------------------------------------------------------------------------
// Phase B: Residual-Only Counterfactual Logit Memory
// ---------------------------------------------------------------------------

bool ClmSidecar::record_counterfactual_fix(
    const int32_t* suffix,
    size_t suffix_len,
    uint8_t scope_id,
    int32_t target_token,
    bool verified_success,
    bool answer_only,
    bool verified_recipe,
    const ClmControlDenylist& denylist)
{
    if (!suffix || suffix_len < kClmMinSuffixLen || suffix_len > kClmMaxSuffixLen) {
        return false;
    }
    if (target_token < 0 || denylist.contains(target_token)) {
        return false;
    }

    const uint64_t tag = compute_clm_tag64(scope_id, suffix, suffix_len);
    uint32_t tail[kClmExactTailLen]{};
    fill_clm_exact_tail(suffix, suffix_len, tail);

    std::unique_lock<std::shared_mutex> lock(mtx_);

    if (!clm_token_valid(target_token, vocab_size_)) {
        return false;
    }
    for (size_t i = 0; i < suffix_len; ++i) {
        if (!clm_token_valid(suffix[i], vocab_size_)) {
            return false;
        }
    }

    bool existed = false;
    ClmRecord* slot = acquire_slot_for_key_locked(
        tag, tail, static_cast<uint8_t>(suffix_len), scope_id, existed);

    if (!existed) {
        const ClmRecord* t2 = find_tier2_locked(
            tag, tail, static_cast<uint8_t>(suffix_len), scope_id);
        if (t2) {
            *slot = *t2;
            existed = true;
        } else {
            slot->tag64 = tag;
            std::memcpy(slot->exact_tail, tail, sizeof(tail));
            slot->suffix_len = static_cast<uint8_t>(suffix_len);
            slot->scope_id = scope_id;
            slot->target_token = -1;
        }
    } else if ((slot->flags & kClmFlagResidual) == 0) {
        // Preserve any cold Tier-2 residual record when Tier-1 only holds a spec entry.
        const ClmRecord* t2 = find_tier2_locked(
            tag, tail, static_cast<uint8_t>(suffix_len), scope_id);
        if (t2 && (t2->flags & kClmFlagResidual) != 0) {
            const uint8_t res_mask = static_cast<uint8_t>(
                kClmFlagResidual | kClmFlagAnswerOnly | kClmFlagVerifiedRecipe);
            slot->target_token = t2->target_token;
            slot->clm_fires = t2->clm_fires;
            slot->clm_successes = t2->clm_successes;
            slot->flags = static_cast<uint8_t>((slot->flags & ~res_mask) | (t2->flags & res_mask));
        }
    }

    const bool has_res = (slot->flags & kClmFlagResidual) != 0 && slot->target_token >= 0;
    if (!has_res || slot->target_token == target_token) {
        slot->target_token = target_token;
        slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagResidual);
        if (answer_only) {
            slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagAnswerOnly);
        } else if (!has_res) {
            slot->flags = static_cast<uint8_t>(slot->flags & ~kClmFlagAnswerOnly);
        }
        if (verified_recipe) {
            slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagVerifiedRecipe);
        }
        inc_pair_halving(slot->clm_fires, slot->clm_successes, verified_success);
        return true;
    }

    // Existing residual targets a different token: only a verified observation
    // for the conflicting target counts as a failure against the old target.
    if (!verified_success) {
        return false;
    }

    const bool existing_verified = (slot->flags & kClmFlagVerifiedRecipe) != 0;
    inc_pair_halving(slot->clm_fires, slot->clm_successes, false);
    const float old_lcb = wilson_lcb(slot->clm_successes, slot->clm_fires);
    const bool should_replace = existing_verified
                                    ? (verified_recipe && old_lcb < 0.75f)
                                    : (verified_recipe || old_lcb < 0.75f);
    if (should_replace) {
        slot->target_token = target_token;
        slot->clm_fires = 1;
        slot->clm_successes = 1;
        slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagResidual);
        if (answer_only) {
            slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagAnswerOnly);
        } else {
            slot->flags = static_cast<uint8_t>(slot->flags & ~kClmFlagAnswerOnly);
        }
        if (verified_recipe) {
            slot->flags = static_cast<uint8_t>(slot->flags | kClmFlagVerifiedRecipe);
        } else {
            slot->flags = static_cast<uint8_t>(slot->flags & ~kClmFlagVerifiedRecipe);
        }
    }
    return true;
}

bool ClmSidecar::find_residual_record(
    const int32_t* context,
    size_t ctx_len,
    uint8_t scope_id,
    ClmRecord& out_rec,
    uint32_t& out_vocab_size) const noexcept
{
    const size_t max_l = std::min(ctx_len, kClmMaxSuffixLen);

    std::shared_lock<std::shared_mutex> lock(mtx_);
    out_vocab_size = vocab_size_;

    for (size_t len = max_l; len >= kClmMinSuffixLen; --len) {
        const int32_t* suffix = context + (ctx_len - len);
        uint32_t tail[kClmExactTailLen]{};
        fill_clm_exact_tail(suffix, len, tail);

        const uint8_t scopes[2] = {scope_id, 0};
        const int n_scopes = (scope_id != 0) ? 2 : 1;

        for (int s = 0; s < n_scopes; ++s) {
            const uint8_t sid = scopes[s];
            const uint64_t tag = compute_clm_tag64(sid, suffix, len);

            const int64_t t1 = find_tier1_index_locked(
                tag, tail, static_cast<uint8_t>(len), sid);
            if (t1 >= 0) {
                const ClmRecord& rec = tier1_[static_cast<size_t>(t1)];
                if ((rec.flags & kClmFlagResidual) != 0) {
                    out_rec = rec;
                    return true;
                }
            }

            const ClmRecord* t2 = find_tier2_locked(
                tag, tail, static_cast<uint8_t>(len), sid);
            if (t2 && (t2->flags & kClmFlagResidual) != 0) {
                out_rec = *t2;
                return true;
            }
        }
    }

    return false;
}

// ---------------------------------------------------------------------------
// Direct Record Upsert & Persistence
// ---------------------------------------------------------------------------

void ClmSidecar::upsert_record(const ClmRecord& rec) {
    if (rec.suffix_len < kClmMinSuffixLen || rec.suffix_len > kClmMaxSuffixLen) {
        return;
    }

    std::unique_lock<std::shared_mutex> lock(mtx_);
    bool existed = false;
    ClmRecord* slot = acquire_slot_for_key_locked(
        rec.tag64, rec.exact_tail, rec.suffix_len, rec.scope_id, existed);
    *slot = rec;
}

bool ClmSidecar::write_cold_tier2_atomic(
    const std::string& path,
    const std::vector<ClmRecord>& records,
    uint32_t vocab_size,
    uint64_t model_hash64,
    std::string* err_out)
{
    std::vector<ClmRecord> sorted;
    sorted.reserve(records.size());
    for (const ClmRecord& r : records) {
        if (r.suffix_len >= kClmMinSuffixLen && r.suffix_len <= kClmMaxSuffixLen) {
            sorted.push_back(r);
        }
    }
    std::sort(sorted.begin(), sorted.end(), record_less_for_sort);
    return write_sorted_records_atomic(path, sorted, vocab_size, model_hash64, err_out);
}

bool ClmSidecar::save_tier1_atomic(const std::string& path, std::string* err_out) const {
    std::vector<ClmRecord> snapshot;
    uint32_t vocab = 0;
    uint64_t mhash = 0;

    {
        std::shared_lock<std::shared_mutex> lock(mtx_);
        snapshot.reserve(tier1_count_);
        for (const ClmRecord& rec : tier1_) {
            if (rec.suffix_len >= kClmMinSuffixLen && rec.suffix_len <= kClmMaxSuffixLen) {
                snapshot.push_back(rec);
            }
        }
        vocab = vocab_size_;
        mhash = model_hash64_;
    }

    std::sort(snapshot.begin(), snapshot.end(), record_less_for_sort);
    return write_sorted_records_atomic(path, snapshot, vocab, mhash, err_out);
}

bool ClmSidecar::load_tier1(const std::string& path, std::string* err_out) {
    const int fd = clm_open_read(path);
    if (fd < 0) {
        set_err(err_out, "Failed to open CLM file for reading: " + path);
        return false;
    }

#if defined(_WIN32)
    struct _stat64 st{};
    const bool stat_ok = (_fstat64(fd, &st) == 0);
#else
    struct stat st{};
    const bool stat_ok = (::fstat(fd, &st) == 0);
#endif
    if (!stat_ok || st.st_size < static_cast<decltype(st.st_size)>(sizeof(ClmHeader))) {
        clm_close(fd);
        set_err(err_out, "Failed to stat CLM file or file too small: " + path);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    ClmHeader hdr{};
    if (!clm_read_all(fd, &hdr, sizeof(hdr))) {
        clm_close(fd);
        set_err(err_out, "Failed to read CLM header: " + path);
        return false;
    }
    if (!validate_header_basic(hdr, file_size, err_out)) {
        clm_close(fd);
        return false;
    }

    std::vector<ClmRecord> loaded(static_cast<size_t>(hdr.num_records));
    const size_t payload_bytes = loaded.size() * sizeof(ClmRecord);
    if (payload_bytes > 0 && !clm_read_all(fd, loaded.data(), payload_bytes)) {
        clm_close(fd);
        set_err(err_out, "Failed to read CLM records: " + path);
        return false;
    }
    clm_close(fd);

    const uint64_t checksum = clm_compute_checksum(hdr, loaded.data(), payload_bytes);
    if (checksum != hdr.checksum_fnv64) {
        set_err(err_out, "CLM payload checksum mismatch: " + path);
        return false;
    }

    std::unique_lock<std::shared_mutex> lock(mtx_);
    if (vocab_size_ != 0 && hdr.vocab_size != 0 && hdr.vocab_size != vocab_size_) {
        set_err(err_out, "CLM vocab_size mismatch: " + path);
        return false;
    }
    if (model_hash64_ != 0 && hdr.model_hash64 != 0 && hdr.model_hash64 != model_hash64_) {
        set_err(err_out, "CLM model_hash64 mismatch: " + path);
        return false;
    }

    const size_t needed_cap = static_cast<size_t>(
        static_cast<double>(loaded.size() + 1) / static_cast<double>(cfg_.max_load_factor)) + 1;
    const size_t new_cap = next_power_of_two(
        std::min(cfg_.max_capacity, std::max(cfg_.initial_capacity, needed_cap)));
    tier1_.assign(new_cap, ClmRecord{});
    tier1_count_ = 0;

    if (vocab_size_ == 0 && hdr.vocab_size != 0) vocab_size_ = hdr.vocab_size;
    if (model_hash64_ == 0 && hdr.model_hash64 != 0) model_hash64_ = hdr.model_hash64;

    for (const ClmRecord& rec : loaded) {
        if (rec.suffix_len < kClmMinSuffixLen || rec.suffix_len > kClmMaxSuffixLen) {
            continue;
        }
        bool existed = false;
        ClmRecord* slot = acquire_slot_for_key_locked(
            rec.tag64, rec.exact_tail, rec.suffix_len, rec.scope_id, existed);
        *slot = rec;
    }
    return true;
}

bool ClmSidecar::attach_cold_tier2(const std::string& path, std::string* err_out) {
    auto mapping = std::make_unique<ColdTierMapping>();

    const uint8_t* base_ptr = nullptr;
    uint64_t file_size = 0;

#if defined(_WIN32)
    std::string map_err;
    if (!hf::win::map_file_read(path, mapping->win_map, map_err)) {
        set_err(err_out, map_err);
        return false;
    }
    base_ptr = static_cast<const uint8_t*>(mapping->win_map.addr);
    file_size = static_cast<uint64_t>(mapping->win_map.size);
#else
    const int fd = clm_open_read(path);
    if (fd < 0) {
        set_err(err_out, "Failed to open Tier-2 CLM file: " + path);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ClmHeader))) {
        clm_close(fd);
        set_err(err_out, "Failed to stat Tier-2 CLM file or file too small: " + path);
        return false;
    }
    file_size = static_cast<uint64_t>(st.st_size);
    void* addr = ::mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
    clm_close(fd);
    if (addr == MAP_FAILED) {
        set_err(err_out, "mmap failed for Tier-2 CLM file: " + path);
        return false;
    }
    mapping->addr = addr;
    mapping->map_size = static_cast<size_t>(file_size);
    base_ptr = static_cast<const uint8_t*>(addr);
#endif

    ClmHeader hdr{};
    std::memcpy(&hdr, base_ptr, sizeof(ClmHeader));
    if (!validate_header_basic(hdr, file_size, err_out)) {
        return false;
    }

    const uint8_t* payload_ptr = base_ptr + sizeof(ClmHeader);
    const auto* recs = reinterpret_cast<const ClmRecord*>(payload_ptr);
    const size_t count = static_cast<size_t>(hdr.num_records);
    const bool fast_attach = clm_env_truthy("NEFON_CLM_COLD_FAST_ATTACH");

    if (fast_attach) {
        // Opt-in fast attach: header validation (magic/version/exact size) already ran above;
        // verify head, tail, and strided tag64 monotonicity without scanning the full 300+ MB file.
        if (!clm_check_boundary_and_sample_sorted(recs, count)) {
            set_err(err_out, "Tier-2 CLM records are not sorted by tag64: " + path);
            return false;
        }
    } else {
        // Default: 100% bit-exact full FNV-1a checksum + full tag64 sortedness verification
        // in a single fused sequential pass with OS readahead hints.
#if defined(_WIN32)
        clm_prefetch_sequential(base_ptr, static_cast<size_t>(file_size));
#else
        (void)::madvise(addr, static_cast<size_t>(file_size), MADV_SEQUENTIAL);
#endif
        bool is_sorted = true;
        const uint64_t checksum = clm_compute_checksum_and_sorted(hdr, recs, count, is_sorted);
        if (checksum != hdr.checksum_fnv64) {
            set_err(err_out, "Tier-2 CLM payload checksum mismatch: " + path);
            return false;
        }
        if (!is_sorted) {
            set_err(err_out, "Tier-2 CLM records are not sorted by tag64: " + path);
            return false;
        }
    }

    mapping->records = (count > 0) ? recs : nullptr;
    mapping->count = count;
    mapping->vocab_size = hdr.vocab_size;
    mapping->model_hash64 = hdr.model_hash64;

    std::unique_lock<std::shared_mutex> lock(mtx_);
    if (vocab_size_ != 0 && hdr.vocab_size != 0 && hdr.vocab_size != vocab_size_) {
        set_err(err_out, "Tier-2 CLM vocab_size mismatch: " + path);
        return false;
    }
    if (model_hash64_ != 0 && hdr.model_hash64 != 0 && hdr.model_hash64 != model_hash64_) {
        set_err(err_out, "Tier-2 CLM model_hash64 mismatch: " + path);
        return false;
    }
    if (vocab_size_ == 0 && hdr.vocab_size != 0) vocab_size_ = hdr.vocab_size;
    if (model_hash64_ == 0 && hdr.model_hash64 != 0) model_hash64_ = hdr.model_hash64;
    cold_ = std::move(mapping);
    return true;
}

void ClmSidecar::detach_cold_tier2() noexcept {
    std::unique_lock<std::shared_mutex> lock(mtx_);
    cold_.reset();
}

void ClmSidecar::clear_tier1() {
    std::unique_lock<std::shared_mutex> lock(mtx_);
    std::fill(tier1_.begin(), tier1_.end(), ClmRecord{});
    tier1_count_ = 0;
}

size_t ClmSidecar::tier1_size() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mtx_);
    return tier1_count_;
}

size_t ClmSidecar::tier1_capacity() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mtx_);
    return tier1_.size();
}

size_t ClmSidecar::tier2_size() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mtx_);
    return cold_ ? cold_->count : 0;
}

bool ClmSidecar::has_tier2() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mtx_);
    return cold_ != nullptr;
}

} // namespace nemochonk
} // namespace hf
