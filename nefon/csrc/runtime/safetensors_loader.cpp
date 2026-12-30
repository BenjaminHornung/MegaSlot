#include "safetensors_loader.hpp"
#include "arena_allocator.cuh"
#include "env_compat.hpp"
#include "hyperfold_config.hpp"

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "json.hpp"

namespace fs = std::filesystem;

namespace hf {

SafetensorsLoader::~SafetensorsLoader() {
    close();
}

namespace {

bool loader_async_h2d_enabled() noexcept {
    const char* v = hf::env::get("NEFON_LOADER_ASYNC_H2D");
    if (!v || v[0] == '\0') return true;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
             std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
             std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0 ||
             std::strcmp(v, "NO") == 0);
}

bool loader_prefetch_shards_enabled() noexcept {
    const char* v = hf::env::get("NEFON_LOADER_PREFETCH_SHARDS");
    if (!v || v[0] == '\0') return false;
    return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
            std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
            std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0 ||
            std::strcmp(v, "YES") == 0);
}

// Separate syscalls: POSIX_FADV_* and MADV_* are integer enums, NOT bitmasks.
void advise_shard_sequential(int fd, void* addr, size_t len) noexcept {
#if !defined(_WIN32)
    if (len == 0) return;
#if defined(POSIX_FADV_SEQUENTIAL)
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, static_cast<off_t>(len), POSIX_FADV_SEQUENTIAL);
    }
#else
    (void)fd;
#endif
#if defined(MADV_SEQUENTIAL)
    if (addr != nullptr && addr != MAP_FAILED) {
        (void)::madvise(addr, len, MADV_SEQUENTIAL);
    }
#else
    (void)addr;
#endif
#else
    (void)fd;
    (void)addr;
    (void)len;
#endif
}

void advise_shard_willneed_range(int fd, void* addr, size_t off, size_t len) noexcept {
#if !defined(_WIN32)
    if (len == 0) return;
#if defined(POSIX_FADV_WILLNEED)
    if (fd >= 0) {
        (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_WILLNEED);
    }
#else
    (void)fd;
    (void)off;
#endif
#if defined(MADV_WILLNEED)
    if (addr != nullptr && addr != MAP_FAILED) {
        (void)::madvise(static_cast<uint8_t*>(addr) + off, len, MADV_WILLNEED);
    }
#else
    (void)addr;
    (void)off;
#endif
#else
    (void)fd;
    (void)addr;
    (void)off;
    (void)len;
#endif
}

struct ShardPrefetchSlice {
    int    fd = -1;
    void*  addr = nullptr;
    size_t size = 0;
};

struct PrefetchTask {
    std::atomic<bool> stop{false};
    std::thread       worker;
};

struct PrefetchRegistry {
    std::mutex mtx;
    std::unordered_map<const SafetensorsLoader*, std::unique_ptr<PrefetchTask>> tasks;
};

// Leaky singleton avoids static destruction order issues if a loader outlives translation-unit statics.
PrefetchRegistry& prefetch_registry() {
    static PrefetchRegistry* reg = new PrefetchRegistry();
    return *reg;
}

void stop_prefetch_for(const SafetensorsLoader* self) noexcept {
    std::unique_ptr<PrefetchTask> task;
    {
        auto& reg = prefetch_registry();
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.tasks.find(self);
        if (it != reg.tasks.end()) {
            task = std::move(it->second);
            reg.tasks.erase(it);
        }
    }
    if (task) {
        task->stop.store(true, std::memory_order_release);
        if (task->worker.joinable()) {
            task->worker.join();
        }
    }
}

void start_prefetch_for(const SafetensorsLoader* self, std::vector<ShardPrefetchSlice> slices) {
    stop_prefetch_for(self);
    if (slices.empty()) return;

    auto task = std::make_unique<PrefetchTask>();
    PrefetchTask* task_ptr = task.get();
    try {
        task->worker = std::thread([task_ptr, slices = std::move(slices)]() noexcept {
            constexpr size_t kPrefetchWindowBytes = 64ULL << 20; // 64 MiB sequential NVMe readahead window
            constexpr size_t kTouchCheckBytes     = 16ULL << 20; // check stop flag every 16 MiB
            size_t page_sz = 4096ULL;
#if !defined(_WIN32)
            const long ps = ::sysconf(_SC_PAGESIZE);
            if (ps > 0) page_sz = static_cast<size_t>(ps);
#endif
            volatile uint8_t sink = 0;
            for (const auto& s : slices) {
                if (task_ptr->stop.load(std::memory_order_acquire)) return;
                if (s.addr == nullptr || s.size < 4096ULL) continue;
                const auto* base = static_cast<const volatile uint8_t*>(s.addr);
                for (size_t off = 0; off < s.size; off += kPrefetchWindowBytes) {
                    if (task_ptr->stop.load(std::memory_order_acquire)) return;
                    const size_t win = std::min(kPrefetchWindowBytes, s.size - off);
                    advise_shard_willneed_range(s.fd, s.addr, off, win);
                    for (size_t sub = 0; sub < win; sub += kTouchCheckBytes) {
                        if (task_ptr->stop.load(std::memory_order_acquire)) return;
                        const size_t sub_end = std::min(win, sub + kTouchCheckBytes);
                        for (size_t p = sub; p < sub_end; p += page_sz) {
                            sink = static_cast<uint8_t>(sink ^ base[off + p]);
                        }
                    }
                }
            }
            (void)sink;
        });
    } catch (...) {
        return;
    }

    auto& reg = prefetch_registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    reg.tasks.emplace(self, std::move(task));
}

} // namespace

void SafetensorsLoader::close() {
    // Stop any background readahead worker before unmapping files or closing fds.
    stop_prefetch_for(this);
    for (int i = 0; i < 2; ++i) {
        if (stage_ev_[i] != nullptr) {
            if (stage_ev_armed_[i]) {
                (void)cudaEventSynchronize(stage_ev_[i]);
                stage_ev_armed_[i] = false;
            }
            (void)cudaEventDestroy(stage_ev_[i]);
            stage_ev_[i] = nullptr;
        }
        if (h_stage_[i] != nullptr) {
            (void)cudaFreeHost(h_stage_[i]);
            h_stage_[i] = nullptr;
        }
    }
    stage_idx_ = 0;
    for (auto& f : files_) {
#if defined(_WIN32)
        hf::win::FileMap fm;
        fm.addr    = f.addr;
        fm.size    = f.size;
        fm.file    = static_cast<HANDLE>(f.win_file);
        fm.mapping = static_cast<HANDLE>(f.win_mapping);
        hf::win::unmap_file(fm);
#else
        if (f.addr != nullptr && f.addr != MAP_FAILED) {
            munmap(f.addr, f.size);
        }
        if (f.fd >= 0) {
            ::close(f.fd);
        }
#endif
    }
    files_.clear();
    tensors_.clear();
    shards_prefetched_ = false;
}

namespace {

struct ParsedShard {
    std::string path;
    int fd = -1;
    void* addr = nullptr;
    size_t fsize = 0;
#if defined(_WIN32)
    void* win_file = nullptr;
    void* win_mapping = nullptr;
#endif
    std::vector<TensorInfo> tensors;
    std::exception_ptr err;

    ParsedShard() = default;
    ~ParsedShard() { release(); }
    ParsedShard(const ParsedShard&) = delete;
    ParsedShard& operator=(const ParsedShard&) = delete;
    ParsedShard(ParsedShard&& o) noexcept
        : path(std::move(o.path)), fd(o.fd), addr(o.addr), fsize(o.fsize),
#if defined(_WIN32)
          win_file(o.win_file), win_mapping(o.win_mapping),
#endif
          tensors(std::move(o.tensors)), err(std::move(o.err)) {
        o.fd = -1;
        o.addr = nullptr;
        o.fsize = 0;
#if defined(_WIN32)
        o.win_file = nullptr;
        o.win_mapping = nullptr;
#endif
    }

    void release() noexcept {
#if defined(_WIN32)
        if (addr != nullptr || win_file != nullptr || win_mapping != nullptr) {
            hf::win::FileMap fm;
            fm.addr    = addr;
            fm.size    = fsize;
            fm.file    = static_cast<HANDLE>(win_file);
            fm.mapping = static_cast<HANDLE>(win_mapping);
            hf::win::unmap_file(fm);
            addr = nullptr;
            fsize = 0;
            win_file = nullptr;
            win_mapping = nullptr;
        }
#else
        if (addr != nullptr && addr != MAP_FAILED) {
            munmap(addr, fsize);
            addr = nullptr;
            fsize = 0;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
    }

    void detach_mapping() noexcept {
        fd = -1;
        addr = nullptr;
        fsize = 0;
#if defined(_WIN32)
        win_file = nullptr;
        win_mapping = nullptr;
#endif
    }
};

void parse_shard_into(const std::string& path, int fidx, ParsedShard& out, bool advise_seq = true) {
    out.path = path;
    try {
#if defined(_WIN32)
        hf::win::FileMap fm;
        std::string err;
        if (!hf::win::map_file_read(path, fm, err)) {
            throw std::runtime_error("SafetensorsLoader: " + err);
        }
        out.fd          = -1;
        out.addr        = fm.addr;
        out.fsize       = fm.size;
        out.win_file    = fm.file;
        out.win_mapping = fm.mapping;
        if (out.fsize < 8) {
            out.release();
            throw std::runtime_error("SafetensorsLoader: invalid file size " + path);
        }
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("SafetensorsLoader: failed to open " + path);
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("SafetensorsLoader: invalid file size " + path);
        }
        out.fd    = fd;
        out.fsize = static_cast<size_t>(st.st_size);
        void* addr = mmap(nullptr, out.fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            out.fd = -1;
            ::close(fd);
            throw std::runtime_error("SafetensorsLoader: mmap failed for " + path);
        }
        out.addr = addr;
        if (advise_seq) {
            advise_shard_sequential(out.fd, out.addr, out.fsize);
        }
#endif

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, out.addr, sizeof(uint64_t));
        if (out.fsize < 8 || hdr_len > out.fsize - 8) {
            out.release();
            throw std::runtime_error("SafetensorsLoader: corrupt header length in " + path);
        }

        const char* hdr_ptr = static_cast<const char*>(out.addr) + 8;
        auto j = nlohmann::json::parse(hdr_ptr, hdr_ptr + hdr_len);
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);

        out.tensors.reserve(j.size());
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& val = it.value();
            TensorInfo info;
            info.name = it.key();
            info.dtype = val.at("dtype").get<std::string>();
            info.shape = val.at("shape").get<std::vector<int64_t>>();
            auto offs = val.at("data_offsets").get<std::vector<size_t>>();
            info.file_idx = fidx;
            info.data_offset = data_base + offs[0];
            info.nbytes = offs[1] - offs[0];
            out.tensors.push_back(std::move(info));
        }
    } catch (...) {
        out.release();
        out.tensors.clear();
        out.err = std::current_exception();
    }
}

} // namespace

void SafetensorsLoader::add_file(const std::string& path, bool advise_seq) {
    ParsedShard shard;
    const int fidx = static_cast<int>(files_.size());
    parse_shard_into(path, fidx, shard, advise_seq);
    if (shard.err) {
        std::rethrow_exception(shard.err);
    }
#if defined(_WIN32)
    files_.push_back(MappedFile{shard.path, shard.fd, shard.addr, shard.fsize, shard.win_file, shard.win_mapping});
#else
    files_.push_back(MappedFile{shard.path, shard.fd, shard.addr, shard.fsize});
#endif
    shard.detach_mapping();
    tensors_.reserve(tensors_.size() + shard.tensors.size());
    for (auto& info : shard.tensors) {
        std::string key = info.name;
        tensors_.emplace(std::move(key), std::move(info));
    }
}

void SafetensorsLoader::init_stage() {
    for (int i = 0; i < 2; ++i) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_stage_[i], STAGE_BYTES, cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming));
        stage_ev_armed_[i] = false;
    }
    stage_idx_ = 0;
}

void SafetensorsLoader::open_directory(const std::string& model_dir, bool prefetch_shards) {
    close();
    std::vector<std::string> shard_paths;
    for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.ends_with(".safetensors")) {
            shard_paths.push_back(entry.path().string());
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty()) {
        throw std::runtime_error("SafetensorsLoader: no .safetensors files in " + model_dir);
    }
    if (shard_paths.size() == 1) {
        tensors_.reserve(100000);
        add_file(shard_paths[0], prefetch_shards);
    } else {
        // Parse shard JSON headers in parallel; each worker writes only to its
        // disjoint ParsedShard slot. Merge deterministically in sorted shard order.
        std::vector<ParsedShard> parsed(shard_paths.size());
        const size_t hw = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
        const size_t n_workers = std::min(shard_paths.size(), std::min<size_t>(hw, 16));
        if (n_workers >= 2) {
            std::atomic<size_t> next_idx{0};
            std::vector<std::thread> workers;
            workers.reserve(n_workers);
            auto worker_fn = [&]() {
                for (;;) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= shard_paths.size()) break;
                    parse_shard_into(shard_paths[i], static_cast<int>(i), parsed[i], prefetch_shards);
                }
            };
            for (size_t t = 0; t + 1 < n_workers; ++t) {
                workers.emplace_back(worker_fn);
            }
            worker_fn();
            for (auto& th : workers) {
                th.join();
            }
        } else {
            for (size_t i = 0; i < shard_paths.size(); ++i) {
                parse_shard_into(shard_paths[i], static_cast<int>(i), parsed[i], prefetch_shards);
            }
        }

        // Propagate the first error in deterministic shard order (RAII unmaps all others).
        for (auto& s : parsed) {
            if (s.err) {
                std::rethrow_exception(s.err);
            }
        }

        size_t total_tensors = 0;
        for (const auto& s : parsed) {
            total_tensors += s.tensors.size();
        }
        // Pre-reserve for Core-v6 (82,918 tensors) to eliminate repeated hash-table rehashes.
        tensors_.reserve(std::max<size_t>(100000, total_tensors));
        files_.reserve(parsed.size());
        for (auto& s : parsed) {
#if defined(_WIN32)
            files_.push_back(MappedFile{s.path, s.fd, s.addr, s.fsize, s.win_file, s.win_mapping});
#else
            files_.push_back(MappedFile{s.path, s.fd, s.addr, s.fsize});
#endif
            s.detach_mapping();
            for (auto& info : s.tensors) {
                std::string key = info.name;
                tensors_.emplace(std::move(key), std::move(info));
            }
        }
    }
    init_stage();
    size_t total_shard_bytes = 0;
    for (const auto& f : files_) {
        total_shard_bytes += f.size;
    }
    const char* mode_tag = "";
    if (prefetch_shards) {
        prefetch_all_shards();
        mode_tag = loader_prefetch_shards_enabled() ? " [async prefetch]" : "";
    } else {
        mode_tag = " [no prefetch]";
    }
    std::fprintf(stderr, "[Loader] Indexed %zu safetensors files (%zu tensors, %.2f GiB) from %s%s\n",
                 files_.size(), tensors_.size(), double(total_shard_bytes) / double(1ULL << 30),
                 model_dir.c_str(), mode_tag);
}

void SafetensorsLoader::prefetch_all_shards() {
    if (shards_prefetched_ || files_.empty()) return;
    shards_prefetched_ = true;
    std::vector<ShardPrefetchSlice> prefetch_slices;
    prefetch_slices.reserve(files_.size());
    for (const auto& f : files_) {
        advise_shard_sequential(f.fd, f.addr, f.size);
        prefetch_slices.push_back(ShardPrefetchSlice{f.fd, f.addr, f.size});
    }
    if (loader_prefetch_shards_enabled()) {
        start_prefetch_for(this, std::move(prefetch_slices));
    } else {
        for (const auto& s : prefetch_slices) {
            advise_shard_willneed_range(s.fd, s.addr, 0, s.size);
        }
    }
}

bool SafetensorsLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorInfo& SafetensorsLoader::get_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("SafetensorsLoader: missing tensor '" + name + "'");
    }
    return it->second;
}

PageIsolationResult SafetensorsLoader::check_tensor_4kib_page_isolated(
    const std::string& name,
    std::string* conflict_tensor,
    size_t page_size) const {
    if (conflict_tensor) conflict_tensor->clear();
    PageIsolationResult res{};
    res.page_size = page_size;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        res.reason = "missing_tensor";
        return res;
    }
    const TensorInfo& te = it->second;
    if (te.file_idx < 0 || static_cast<size_t>(te.file_idx) >= files_.size()) {
        res.reason = "invalid_file_idx";
        return res;
    }
    const size_t fsize = files_[static_cast<size_t>(te.file_idx)].size;
    std::vector<TensorPageRange> others;
    std::vector<const std::string*> other_names;
    others.reserve(tensors_.size());
    other_names.reserve(tensors_.size());
    for (const auto& kv : tensors_) {
        if (kv.first == name) continue;
        if (kv.second.file_idx != te.file_idx) continue;
        others.push_back(TensorPageRange{kv.second.data_offset, kv.second.nbytes});
        other_names.push_back(&kv.first);
    }
    res = check_tensor_page_isolated(
        TensorPageRange{te.data_offset, te.nbytes},
        others.data(), others.size(), fsize, page_size);
    if (!res.isolated && conflict_tensor &&
        (std::strcmp(res.reason, "shared_page") == 0 ||
         std::strcmp(res.reason, "neighbor_overflow") == 0) &&
        res.conflict_idx < other_names.size()) {
        *conflict_tensor = *other_names[res.conflict_idx];
    }
    return res;
}

const void* SafetensorsLoader::raw_ptr(const std::string& name) const {
    const auto& info = get_info(name);
    const auto& f = files_[static_cast<size_t>(info.file_idx)];
    return static_cast<const uint8_t*>(f.addr) + info.data_offset;
}

void SafetensorsLoader::copy_to_host(const std::string& name, void* dst, size_t expected_bytes) const {
    const auto& info = get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsLoader: size mismatch for '" + name + "': got " +
                                 std::to_string(info.nbytes) + ", expected " + std::to_string(expected_bytes));
    }
    std::memcpy(dst, raw_ptr(name), info.nbytes);
}

void SafetensorsLoader::copy_to_gpu(const std::string& name, void* d_dst, size_t expected_bytes,
                                    cudaStream_t stream) const {
    const auto& info = get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsLoader: GPU size mismatch for '" + name + "': got " +
                                 std::to_string(info.nbytes) + ", expected " + std::to_string(expected_bytes));
    }
    const bool async_h2d = loader_async_h2d_enabled();
    const uint8_t* src = static_cast<const uint8_t*>(raw_ptr(name));
    uint8_t* dst = static_cast<uint8_t*>(d_dst);
    size_t remaining = info.nbytes;
    size_t off = 0;
    while (remaining > 0) {
        const int idx = stage_idx_;
        stage_idx_ ^= 1;
        if (stage_ev_armed_[idx]) {
            HF_CUDA_CHECK(cudaEventSynchronize(stage_ev_[idx]));
            stage_ev_armed_[idx] = false;
        }
        size_t chunk = std::min(remaining, STAGE_BYTES);
        std::memcpy(h_stage_[idx], src + off, chunk);
        HF_CUDA_CHECK(cudaMemcpyAsync(dst + off, h_stage_[idx], chunk, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaEventRecord(stage_ev_[idx], stream));
        stage_ev_armed_[idx] = true;
        off += chunk;
        remaining -= chunk;
    }
    if (!async_h2d) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void SafetensorsLoader::load_ngram_shards_to_host(int16_t* dst_base, size_t dst_bytes) const {
    const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    size_t total_copied = 0;
    for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
        std::string key = pfx + std::to_string(s) + ".trellis";
        const auto& info = get_info(key);
        if (total_copied + info.nbytes > dst_bytes) {
            throw std::runtime_error("SafetensorsLoader: ngram_table HugePage buffer too small");
        }
        std::memcpy(reinterpret_cast<uint8_t*>(dst_base) + total_copied, raw_ptr(key), info.nbytes);
        total_copied += info.nbytes;
    }
    std::fprintf(stderr, "[Loader] Loaded 128 EXL3-4bpw ngram shards (%.2f GiB) into 2MB HugePages\n",
                 double(total_copied) / double(1ULL << 30));
}

std::vector<SafetensorsLoader::NgramShardLocation> SafetensorsLoader::get_ngram_shard_locations() const {
    const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    std::vector<NgramShardLocation> out;
    out.reserve(ModelConfig::PLE_NGRAM_SHARDS);
    for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
        std::string key = pfx + std::to_string(s) + ".trellis";
        const auto& info = get_info(key);
        NgramShardLocation loc;
        loc.path        = files_[static_cast<size_t>(info.file_idx)].path;
        loc.file_offset = info.data_offset;
        loc.nbytes      = info.nbytes;
        out.push_back(std::move(loc));
    }
    return out;
}

} // namespace hf
