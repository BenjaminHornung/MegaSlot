#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {

struct TensorInfo {
    std::string name;
    std::string dtype; // "F16", "BF16", "F32", "I16", "I32", "I64", "U8"
    std::vector<int64_t> shape;
    int file_idx = -1;
    size_t data_offset = 0; // absolute byte offset inside file
    size_t nbytes = 0;
};

struct TensorPageRange {
    size_t data_offset = 0;
    size_t nbytes = 0;
};

struct PageIsolationResult {
    bool isolated = false;
    size_t page_size = 4096;
    size_t aligned_offset = 0;
    size_t aligned_len = 0;
    size_t offset_mod = 0;
    size_t end_mod = 0;
    size_t conflict_idx = 0;
    size_t overlap_offset = 0;
    size_t overlap_nbytes = 0;
    const char* reason = "uninitialized";
};

// Pure fail-closed check verifying that `target` begins on an exact `page_size`
// boundary and that its page-rounded span [aligned_offset, aligned_offset + aligned_len)
// does not share ANY `page_size` page with any non-empty tensor in `other_tensors`.
// Prevents amdkfd 4-KiB cross-tensor overlap rejections (Wave-68 Bug #1).
inline PageIsolationResult check_tensor_page_isolated(
    const TensorPageRange& target,
    const TensorPageRange* other_tensors,
    size_t other_count,
    size_t file_size,
    size_t page_size = 4096) noexcept {
    PageIsolationResult res{};
    res.page_size = page_size;
    if (page_size == 0 || (page_size & (page_size - 1)) != 0) {
        res.reason = "invalid_page_size";
        return res;
    }
    if (target.nbytes == 0) {
        res.reason = "empty_tensor";
        return res;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (target.data_offset > max_sz - target.nbytes) {
        res.reason = "offset_overflow";
        return res;
    }
    const size_t target_end = target.data_offset + target.nbytes;
    if (file_size == 0 || target_end > file_size) {
        res.reason = "beyond_eof";
        return res;
    }
    const size_t mask = page_size - 1;
    res.offset_mod = target.data_offset & mask;
    res.end_mod = target_end & mask;
    if (res.offset_mod != 0) {
        res.reason = "unaligned_start";
        return res;
    }
    if (target.nbytes > max_sz - mask) {
        res.reason = "len_overflow";
        return res;
    }
    const size_t aligned_len = (target.nbytes + mask) & ~mask;
    if (target.data_offset > max_sz - aligned_len) {
        res.reason = "end_overflow";
        return res;
    }
    const size_t t_lo = target.data_offset;
    const size_t t_hi = t_lo + aligned_len;
    res.aligned_offset = t_lo;
    res.aligned_len = aligned_len;

    if (other_count > 0 && other_tensors == nullptr) {
        res.reason = "null_neighbor_array";
        return res;
    }
    for (size_t i = 0; i < other_count; ++i) {
        const TensorPageRange& o = other_tensors[i];
        if (o.nbytes == 0) continue;
        if (o.data_offset > max_sz - o.nbytes) {
            res.conflict_idx = i;
            res.overlap_offset = o.data_offset;
            res.overlap_nbytes = o.nbytes;
            res.reason = "neighbor_overflow";
            return res;
        }
        const size_t o_end = o.data_offset + o.nbytes;
        const size_t o_lo = o.data_offset & ~mask;
        if (o_end > max_sz - mask) {
            res.conflict_idx = i;
            res.overlap_offset = o.data_offset;
            res.overlap_nbytes = o.nbytes;
            res.reason = "neighbor_overflow";
            return res;
        }
        const size_t o_hi = (o_end + mask) & ~mask;
        if (!(o_hi <= t_lo || t_hi <= o_lo)) {
            res.conflict_idx = i;
            res.overlap_offset = o.data_offset;
            res.overlap_nbytes = o.nbytes;
            res.reason = "shared_page";
            return res;
        }
    }
    res.isolated = true;
    res.reason = "ok";
    return res;
}

// Pure C++20 zero-repack safetensors reader supporting multi-shard directories.
// Uses POSIX mmap + reusable pinned staging buffer to load directly into GPU/HugePage arenas.
class SafetensorsLoader {
public:
    SafetensorsLoader() = default;
    ~SafetensorsLoader();

    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;

    // Index all model-*.safetensors and optional ngram_embedding.safetensors in `model_dir`.
    // When `prefetch_shards` is false, maps headers/tensors without issuing all-shard
    // MADV_SEQUENTIAL/MADV_WILLNEED or starting the background prefetch thread.
    void open_directory(const std::string& model_dir, bool prefetch_shards = true);
    // Trigger shard readahead hints (MADV_WILLNEED + optional async prefetch thread) on demand.
    void prefetch_all_shards();
    void close();

    bool has_tensor(const std::string& name) const;
    const TensorInfo& get_info(const std::string& name) const;
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

    // Fail-closed check whether `name` is strictly page_size-aligned and shares zero
    // pages with any other non-empty tensor in the same safetensors shard.
    PageIsolationResult check_tensor_4kib_page_isolated(
        const std::string& name,
        std::string* conflict_tensor = nullptr,
        size_t page_size = 4096) const;

    // Zero-copy pointer into mmap'd file (valid until close()).
    const void* raw_ptr(const std::string& name) const;

    // Copy raw bytes to host memory (HugePage or CPU).
    void copy_to_host(const std::string& name, void* dst, size_t expected_bytes = 0) const;

    // Copy raw bytes directly to GPU memory using pinned staging buffer (no host RAM spike).
    void copy_to_gpu(const std::string& name, void* d_dst, size_t expected_bytes = 0,
                     cudaStream_t stream = nullptr) const;

    // Load all 128 ngram_embedding trellis shards contiguously into HugePage host slab.
    void load_ngram_shards_to_host(int16_t* dst_base, size_t dst_bytes) const;

    struct NgramShardLocation {
        std::string path;
        size_t file_offset = 0;
        size_t nbytes = 0;
    };
    // Return file path + offset + byte size of all 128 ngram_embedding shards for direct mmap.
    std::vector<NgramShardLocation> get_ngram_shard_locations() const;

private:
    struct MappedFile {
        std::string path;
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
#if defined(_WIN32)
        void* win_file = nullptr;
        void* win_mapping = nullptr;
#endif
    };

    void add_file(const std::string& path, bool advise_seq = true);
    void init_stage();

    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    bool shards_prefetched_ = false;
    void* h_stage_[2] = {nullptr, nullptr};
    cudaEvent_t stage_ev_[2] = {nullptr, nullptr};
    mutable bool stage_ev_armed_[2] = {false, false};
    mutable int stage_idx_ = 0;
    static constexpr size_t STAGE_BYTES = 32ULL << 20; // 32 MiB pinned bounce buffer (x2 double-buffered)
};

} // namespace hf
