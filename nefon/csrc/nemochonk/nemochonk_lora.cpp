#include "nemochonk_lora.hpp"
#include "nemochonk_lora_int8.hpp"
#include "json.hpp"

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace hf {
namespace nemochonk {

namespace {

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &f_bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        uint16_t mant = static_cast<uint16_t>((abs_u >> 13) & 0x03FFu);
        if (mant == 0) mant = 0x0200u;
        return static_cast<uint16_t>(sign | 0x7C00u | mant);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) {
            return sign;
        }
        const uint32_t f_exp = abs_u >> 23;
        const uint32_t mant24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - f_exp; // in [14, 24]
        uint32_t q = mant24 >> shift;
        const uint32_t rem = mant24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u))) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }

    const uint32_t f_exp = abs_u >> 23;
    uint32_t h_exp = f_exp - 112u;
    uint32_t mant = (abs_u & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            ++h_exp;
        }
    }
    if (h_exp >= 31u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | mant);
}

bool starts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

std::string strip_prefix(const std::string& s, const char* prefix) {
    if (starts_with(s, prefix)) {
        return s.substr(std::strlen(prefix));
    }
    return s;
}

std::string strip_suffix(const std::string& s, const char* suffix) {
    if (ends_with(s, suffix)) {
        return s.substr(0, s.size() - std::strlen(suffix));
    }
    return s;
}

bool parse_nonneg_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    int64_t val = 0;
    for (char ch : s) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
        val = val * 10 + (ch - '0');
        if (val > 1000000) return false;
    }
    out = static_cast<int>(val);
    return true;
}

void assert_not_forbidden_key(
    const std::string& raw_key,
    const std::string& normalized_check,
    bool allow_gdp = false)
{
    static constexpr const char* kForbiddenPrefixes[] = {
        "vision_",
        "vision_encoder.",
        "mm_embeddings.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "mtp_",
        "mtp_layers.",
    };
    static constexpr const char* kForbiddenSubstrings[] = {
        ".experts.",
        ".w_beta",
        ".w_decay",
        ".q_conv1d",
        ".k_conv1d",
        ".v_conv1d",
        ".o_norm",
        ".decay.",
        "wide_residual",
        "_connection.",
        "router_biases",
        ".gate.",
    };

    auto check_str = [&](const std::string& s) {
        if (s.find(".experts.") != std::string::npos || ends_with(s, ".experts")) {
            throw std::runtime_error(
                "SwiftLoRA: forbidden LoRA target on MXFP4 routed experts: '" + raw_key + "'");
        }
        for (const char* p : kForbiddenPrefixes) {
            if (starts_with(s, p)) {
                throw std::runtime_error(
                    "SwiftLoRA: forbidden LoRA target on vision/MTP module: '" + raw_key + "'");
            }
        }
        if (!allow_gdp && s.find(".wo_gate") != std::string::npos) {
            throw std::runtime_error(
                "SwiftLoRA: forbidden LoRA target on GDP/non-LoRA module: '" + raw_key + "'");
        }
        for (const char* tok : kForbiddenSubstrings) {
            if (s.find(tok) != std::string::npos) {
                throw std::runtime_error(
                    "SwiftLoRA: forbidden LoRA target on GDP/non-LoRA module: '" + raw_key + "'");
            }
        }
        if (ends_with(s, ".gate") || ends_with(s, ".gate.weight")) {
            throw std::runtime_error(
                "SwiftLoRA: forbidden LoRA target on MoE router gate: '" + raw_key + "'");
        }
    };

    check_str(raw_key);
    check_str(normalized_check);
}

// Single-file CPU-only safetensors mmap reader (zero CUDA/HIP calls).
struct CpuSafetensorsFile {
    struct TensorEntry {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t data_offset = 0;
        size_t nbytes = 0;
    };

    int fd = -1;
    void* addr = nullptr;
    size_t size = 0;
    size_t data_base = 0;
#if defined(_WIN32)
    void* win_file = nullptr;
    void* win_mapping = nullptr;
#endif
    std::vector<std::string> ordered_keys;
    std::unordered_map<std::string, TensorEntry> entries;

    ~CpuSafetensorsFile() { close(); }

    void close() {
#if defined(_WIN32)
        if (addr != nullptr) {
            hf::win::FileMap fm;
            fm.addr = addr;
            fm.size = size;
            fm.file = static_cast<HANDLE>(win_file);
            fm.mapping = static_cast<HANDLE>(win_mapping);
            hf::win::unmap_file(fm);
            addr = nullptr;
            win_file = nullptr;
            win_mapping = nullptr;
        }
#else
        if (addr != nullptr && addr != MAP_FAILED) {
            munmap(addr, size);
            addr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0;
        data_base = 0;
        ordered_keys.clear();
        entries.clear();
    }

    void open(const std::string& path) {
        close();
#if defined(_WIN32)
        hf::win::FileMap fm;
        std::string err;
        if (!hf::win::map_file_read(path, fm, err)) {
            throw std::runtime_error("SwiftLoRA: failed to open '" + path + "': " + err);
        }
        addr = fm.addr;
        size = fm.size;
        win_file = fm.file;
        win_mapping = fm.mapping;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("SwiftLoRA: failed to open '" + path + "'");
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            close();
            throw std::runtime_error("SwiftLoRA: invalid safetensors file '" + path + "'");
        }
        size = static_cast<size_t>(st.st_size);
        addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            addr = nullptr;
            close();
            throw std::runtime_error("SwiftLoRA: mmap failed for '" + path + "'");
        }
#endif
        if (size < 8) {
            close();
            throw std::runtime_error("SwiftLoRA: truncated safetensors header in '" + path + "'");
        }

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, addr, sizeof(uint64_t));
        if (hdr_len == 0 || 8ULL + hdr_len > size) {
            close();
            throw std::runtime_error("SwiftLoRA: corrupt safetensors header length in '" + path + "'");
        }
        data_base = 8 + static_cast<size_t>(hdr_len);

        const char* hdr_ptr = static_cast<const char*>(addr) + 8;
        nlohmann::json hdr = nlohmann::json::parse(hdr_ptr, hdr_ptr + hdr_len);
        if (!hdr.is_object()) {
            close();
            throw std::runtime_error("SwiftLoRA: safetensors header is not a JSON object in '" + path + "'");
        }

        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            TensorEntry e;
            e.dtype = v.at("dtype").get<std::string>();
            e.shape = v.at("shape").get<std::vector<int64_t>>();
            const auto offs = v.at("data_offsets").get<std::vector<size_t>>();
            if (offs.size() != 2 || offs[0] > offs[1] || data_base + offs[1] > size) {
                close();
                throw std::runtime_error("SwiftLoRA: invalid data_offsets for '" + it.key() + "'");
            }
            e.data_offset = data_base + offs[0];
            e.nbytes = offs[1] - offs[0];
            ordered_keys.push_back(it.key());
            entries.emplace(it.key(), std::move(e));
        }
    }

    const void* raw_ptr(const TensorEntry& e) const {
        return static_cast<const uint8_t*>(addr) + e.data_offset;
    }
};

std::vector<float> decode_tensor_f32(
    const std::string& name,
    const CpuSafetensorsFile::TensorEntry& entry,
    const void* raw,
    int& out_rows,
    int& out_cols)
{
    if (entry.shape.size() != 2 || entry.shape[0] <= 0 || entry.shape[1] <= 0) {
        throw std::runtime_error("SwiftLoRA: expected 2D non-empty tensor for '" + name + "'");
    }
    out_rows = static_cast<int>(entry.shape[0]);
    out_cols = static_cast<int>(entry.shape[1]);
    const size_t ne = static_cast<size_t>(out_rows) * static_cast<size_t>(out_cols);

    std::vector<float> out(ne);
    if (entry.dtype == "F32") {
        if (entry.nbytes != ne * sizeof(float)) {
            throw std::runtime_error("SwiftLoRA: F32 byte size mismatch for '" + name + "'");
        }
        std::memcpy(out.data(), raw, ne * sizeof(float));
    } else if (entry.dtype == "BF16" || entry.dtype == "F16") {
        if (entry.nbytes != ne * sizeof(uint16_t)) {
            throw std::runtime_error("SwiftLoRA: " + entry.dtype + " byte size mismatch for '" + name + "'");
        }
        const auto* src = static_cast<const uint8_t*>(raw);
        const bool bf16 = entry.dtype == "BF16";
        for (size_t i = 0; i < ne; ++i) {
            uint16_t bits;
            std::memcpy(&bits, src + i * sizeof(bits), sizeof(bits));
            out[i] = bf16 ? bf16_bits_to_f32(bits) : fp16_bits_to_f32(bits);
        }
    } else {
        throw std::runtime_error(
            "SwiftLoRA: unsupported dtype '" + entry.dtype + "' for '" + name + "' (expected F32/BF16/F16)");
    }
    return out;
}

template <typename Fn>
void parallel_rows(int n, int max_threads, Fn&& fn) {
    if (n <= 0) return;
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int default_nt = (hw > 0) ? std::min(16, hw) : 4;
    const int nt = std::max(1, std::min(n, (max_threads > 0) ? max_threads : default_nt));
    if (nt <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        workers.emplace_back([&, t, nt]() {
            const int i0 = (t * n) / nt;
            const int i1 = ((t + 1) * n) / nt;
            for (int i = i0; i < i1; ++i) fn(i);
        });
    }
    const int i1_0 = n / nt;
    for (int i = 0; i < i1_0; ++i) fn(i);
    for (auto& w : workers) w.join();
}

int resolve_thread_count(int out_dim, int in_dim, int num_threads) {
    const size_t work = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    if (work < 32768 || out_dim < 4) return 1;
    return num_threads;
}

std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool try_parse_finite_float_exact(const std::string& s, float& out) {
    if (s.empty()) return false;
    if (std::isspace(static_cast<unsigned char>(s.front())) ||
        std::isspace(static_cast<unsigned char>(s.back()))) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const float val = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || errno == ERANGE || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

enum class FoldDtype { BF16, F16, F32 };

struct FoldEntry {
    float scale;
    const SwiftLoRAAdapter::TargetPair* tp;
};

void stage_int8_scales(
    const lora_int8::SafetensorsTensorView& tv,
    std::vector<uint16_t>& dst_f16,
    std::vector<float>& dst_f32,
    const std::string& module_name)
{
    uint64_t nel_u64 = 0u;
    if (!tv.numel(nel_u64)) {
        throw std::runtime_error("SwiftLoRA: scale numel overflow for '" + module_name + "'");
    }
    const size_t nel = static_cast<size_t>(nel_u64);
    dst_f16.resize(nel);
    if (tv.dtype == lora_int8::TensorDType::F32) {
        dst_f32.resize(nel);
        std::memcpy(dst_f32.data(), tv.data, nel * sizeof(float));
        for (size_t i = 0; i < nel; ++i) {
            if (!std::isfinite(dst_f32[i])) {
                throw std::runtime_error("SwiftLoRA: non-finite F32 scale in '" + tv.name + "'");
            }
            dst_f16[i] = lora_int8::f32_to_f16_bits_clamped(dst_f32[i]);
        }
    } else if (tv.dtype == lora_int8::TensorDType::F16) {
        dst_f32.clear();
        std::memcpy(dst_f16.data(), tv.data, nel * sizeof(uint16_t));
        for (size_t i = 0; i < nel; ++i) {
            if (!std::isfinite(lora_int8::f16_bits_to_f32(dst_f16[i]))) {
                throw std::runtime_error("SwiftLoRA: non-finite F16 scale in '" + tv.name + "'");
            }
        }
    } else if (tv.dtype == lora_int8::TensorDType::BF16) {
        dst_f32.clear();
        for (size_t i = 0; i < nel; ++i) {
            uint16_t bits = 0u;
            std::memcpy(&bits, tv.data + i * sizeof(uint16_t), sizeof(uint16_t));
            const float f = lora_int8::bf16_bits_to_f32(bits);
            if (!std::isfinite(f)) {
                throw std::runtime_error("SwiftLoRA: non-finite BF16 scale in '" + tv.name + "'");
            }
            dst_f16[i] = lora_int8::f32_to_f16_bits_clamped(f);
        }
    } else {
        throw std::runtime_error("SwiftLoRA: unsupported scale dtype in '" + tv.name + "'");
    }
}

bool header_wht_rotated_flag(const lora_int8::SafetensorsHeaderView& hdr) noexcept {
    for (const char* key : {"wht_rotated", "wht32_applied", "wht32"}) {
        const auto it = hdr.metadata.find(key);
        if (it != hdr.metadata.end() &&
            lora_int8::parse_prefer_int8_env_value(it->second.c_str())) {
            return true;
        }
    }
    return false;
}

SwiftLoRAAdapter::TargetPair::Int8Payload stage_packed_module_int8(
    const lora_int8::PackedLoraModuleView& mv,
    bool wht_rotated)
{
    using Mode = SwiftLoRAAdapter::TargetPair::Int8BScaleMode;
    SwiftLoRAAdapter::TargetPair::Int8Payload p;
    p.rank = static_cast<int>(mv.rank);
    p.out_dim = static_cast<int>(mv.d_out);
    p.in_dim = static_cast<int>(mv.d_in);
    p.bf16_ranks = static_cast<int>(mv.bf16_ranks);
    p.int8_ranks = static_cast<int>(mv.int8_ranks);
    p.wht_rotated = wht_rotated;

    if (mv.bf16_ranks > 0) {
        if (!mv.rank_order || !mv.a_bf16 || !mv.b_bf16) {
            throw std::runtime_error("SwiftLoRA: missing BF16 hot-rank tensors for '" + mv.module_name + "'");
        }
        p.rank_order.resize(static_cast<size_t>(mv.rank));
        std::memcpy(p.rank_order.data(), mv.rank_order->data, static_cast<size_t>(mv.rank) * sizeof(int32_t));
        const size_t a_hot_cnt = static_cast<size_t>(mv.bf16_ranks) * static_cast<size_t>(mv.d_in);
        const size_t b_hot_cnt = static_cast<size_t>(mv.d_out) * static_cast<size_t>(mv.bf16_ranks);
        p.a_hot_bf16.resize(a_hot_cnt);
        p.b_hot_bf16.resize(b_hot_cnt);
        std::memcpy(p.a_hot_bf16.data(), mv.a_bf16->data, a_hot_cnt * sizeof(uint16_t));
        std::memcpy(p.b_hot_bf16.data(), mv.b_bf16->data, b_hot_cnt * sizeof(uint16_t));
    }

    if (mv.int8_ranks > 0) {
        if (!mv.a_int8 || !mv.a_scale || !mv.b_int8 || !mv.b_scale) {
            throw std::runtime_error("SwiftLoRA: missing INT8 cold tensors for '" + mv.module_name + "'");
        }
        const size_t a_n = static_cast<size_t>(mv.int8_ranks) * static_cast<size_t>(mv.d_in);
        const size_t b_n = static_cast<size_t>(mv.d_out) * static_cast<size_t>(mv.int8_ranks);
        p.a_q8.resize(a_n);
        p.b_q8.resize(b_n);
        std::memcpy(p.a_q8.data(), mv.a_int8->data, a_n);
        std::memcpy(p.b_q8.data(), mv.b_int8->data, b_n);
        stage_int8_scales(*mv.a_scale, p.a_scales_f16, p.a_scales_f32, mv.module_name);
        stage_int8_scales(*mv.b_scale, p.b_scales_f16, p.b_scales_f32, mv.module_name);

        if (mv.b_scale_groups > 0) {
            p.b_scale_mode = Mode::PerGroup;
            p.rank_group_size = static_cast<int>(mv.int8_ranks / mv.b_scale_groups);
        } else if (mv.b_scale_axis == lora_int8::BScaleAxis::Row) {
            p.b_scale_mode = Mode::PerRow;
            p.rank_group_size = 0;
        } else {
            p.b_scale_mode = Mode::PerRank;
            p.rank_group_size = 0;
        }
    }

    p.populated = true;
    if (!p.valid()) {
        throw std::runtime_error("SwiftLoRA: staged INT8 payload failed validation for '" + mv.module_name + "'");
    }
    return p;
}

// Reconstructs FP32 A [rank, in_dim] and B [out_dim, rank] on demand for CPU fallback folding.
void dequantize_payload_for_fold(
    const SwiftLoRAAdapter::TargetPair::Int8Payload& p,
    const std::string& name,
    std::vector<float>& a_out,
    std::vector<float>& b_out)
{
    using Mode = SwiftLoRAAdapter::TargetPair::Int8BScaleMode;
    if (!p.valid()) {
        throw std::runtime_error("SwiftLoRA: invalid staged INT8 payload during fallback fold for '" + name + "'");
    }
    const int r = p.rank;
    const int d_in = p.in_dim;
    const int d_out = p.out_dim;
    const int k_hot = p.bf16_ranks;
    const int cold = p.int8_ranks;

    a_out.assign(static_cast<size_t>(r) * static_cast<size_t>(d_in), 0.0f);
    b_out.assign(static_cast<size_t>(d_out) * static_cast<size_t>(r), 0.0f);

    if (k_hot > 0) {
        for (int h = 0; h < k_hot; ++h) {
            const size_t src_row = static_cast<size_t>(h) * static_cast<size_t>(d_in);
            const size_t dst_row = static_cast<size_t>(h) * static_cast<size_t>(d_in);
            for (int i = 0; i < d_in; ++i) {
                a_out[dst_row + static_cast<size_t>(i)] = bf16_bits_to_f32(p.a_hot_bf16[src_row + static_cast<size_t>(i)]);
            }
        }
        for (int o = 0; o < d_out; ++o) {
            const size_t src_row = static_cast<size_t>(o) * static_cast<size_t>(k_hot);
            const size_t dst_row = static_cast<size_t>(o) * static_cast<size_t>(r);
            for (int h = 0; h < k_hot; ++h) {
                b_out[dst_row + static_cast<size_t>(h)] = bf16_bits_to_f32(p.b_hot_bf16[src_row + static_cast<size_t>(h)]);
            }
        }
    }

    if (cold > 0) {
        auto read_a_sc = [&](size_t c) noexcept -> float {
            return p.a_scales_f32.empty() ? lora_int8::f16_bits_to_f32(p.a_scales_f16[c]) : p.a_scales_f32[c];
        };
        auto read_b_sc = [&](size_t idx) noexcept -> float {
            return p.b_scales_f32.empty() ? lora_int8::f16_bits_to_f32(p.b_scales_f16[idx]) : p.b_scales_f32[idx];
        };

        // W60A: group-scaled payloads carry the real scales in the FP32 sidecars (per-rank scales are identity).
        const bool grp = (p.scale_group > 0) && !p.a_group_scales_f32.empty() && !p.b_group_scales_f32.empty();
        const int grp_w = grp ? p.scale_group : 0;
        const int a_ng = grp ? ((d_in + grp_w - 1) / grp_w) : 0;
        const int b_ng = grp ? ((d_out + grp_w - 1) / grp_w) : 0;
        for (int c = 0; c < cold; ++c) {
            const float asc = read_a_sc(static_cast<size_t>(c));
            const int8_t* src = p.a_q8.data() + static_cast<size_t>(c) * static_cast<size_t>(d_in);
            float* dst = a_out.data() + static_cast<size_t>(k_hot + c) * static_cast<size_t>(d_in);
            const float* a_g = grp ? p.a_group_scales_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(a_ng) : nullptr;
            for (int i = 0; i < d_in; ++i) {
                dst[static_cast<size_t>(i)] = static_cast<float>(src[static_cast<size_t>(i)]) *
                                              (grp ? a_g[i / grp_w] : asc);
            }
        }

        const bool has_hi = !p.b_hi_q8.empty();
        const int hi_grp = (p.rank_group_size > 0) ? p.rank_group_size : 32;
        for (int o = 0; o < d_out; ++o) {
            const int8_t* src = p.b_q8.data() + static_cast<size_t>(o) * static_cast<size_t>(cold);
            float* dst = b_out.data() + static_cast<size_t>(o) * static_cast<size_t>(r) + static_cast<size_t>(k_hot);
            if (grp) {
                for (int c = 0; c < cold; ++c) {
                    const float* b_g = p.b_group_scales_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(b_ng);
                    dst[static_cast<size_t>(c)] = static_cast<float>(src[static_cast<size_t>(c)]) *
                                                  b_g[static_cast<size_t>(o) / static_cast<size_t>(grp_w)];
                }
            } else if (p.b_scale_mode == Mode::PerRank) {
                for (int c = 0; c < cold; ++c) {
                    dst[static_cast<size_t>(c)] = static_cast<float>(src[static_cast<size_t>(c)]) * read_b_sc(static_cast<size_t>(c));
                }
            } else if (p.b_scale_mode == Mode::PerRow) {
                const float bsc = read_b_sc(static_cast<size_t>(o));
                for (int c = 0; c < cold; ++c) {
                    dst[static_cast<size_t>(c)] = static_cast<float>(src[static_cast<size_t>(c)]) * bsc;
                }
            } else {
                const int gs = p.rank_group_size;
                const int ng = cold / gs;
                for (int g = 0; g < ng; ++g) {
                    const float bsc = read_b_sc(static_cast<size_t>(o * ng + g));
                    const int c0 = g * gs;
                    for (int j = 0; j < gs; ++j) {
                        dst[static_cast<size_t>(c0 + j)] = static_cast<float>(src[static_cast<size_t>(c0 + j)]) * bsc;
                    }
                }
            }
            if (has_hi) {
                const float hi_sc = lora_int8::f16_bits_to_f32(p.b_hi_scales_f16[static_cast<size_t>(o)]);
                const int8_t* hi_src = p.b_hi_q8.data() + static_cast<size_t>(o) * static_cast<size_t>(hi_grp);
                const int n_hi = std::min(hi_grp, cold);
                for (int c = 0; c < n_hi; ++c) {
                    dst[static_cast<size_t>(c)] += static_cast<float>(hi_src[static_cast<size_t>(c)]) * hi_sc;
                }
            }
        }

        if (p.wht_rotated) {
            if ((cold % 32) != 0) {
                throw std::runtime_error("SwiftLoRA: wht_rotated payload requires int8_ranks % 32 == 0 for '" + name + "'");
            }
            const int ng = cold / 32;
            std::array<float, 32> tmp{};
            for (int g = 0; g < ng; ++g) {
                const int c0 = g * 32;
                for (int i = 0; i < d_in; ++i) {
                    for (int k = 0; k < 32; ++k) {
                        tmp[static_cast<size_t>(k)] = a_out[static_cast<size_t>(k_hot + c0 + k) * static_cast<size_t>(d_in) + static_cast<size_t>(i)];
                    }
                    lora_int8::wht32_inplace(tmp.data());
                    for (int k = 0; k < 32; ++k) {
                        a_out[static_cast<size_t>(k_hot + c0 + k) * static_cast<size_t>(d_in) + static_cast<size_t>(i)] = tmp[static_cast<size_t>(k)];
                    }
                }
                for (int o = 0; o < d_out; ++o) {
                    lora_int8::wht32_inplace(b_out.data() + static_cast<size_t>(o) * static_cast<size_t>(r) + static_cast<size_t>(k_hot + c0));
                }
            }
        }
    }
}

void fold_entries_into_buffer(
    const std::string& mistral_weight_name,
    const std::vector<FoldEntry>& entries,
    FoldDtype dtype,
    void* dst_buf,
    int out_dim,
    int in_dim,
    int num_threads)
{
    if (dst_buf == nullptr) {
        const char* kind = (dtype == FoldDtype::BF16) ? "w_bf16"
            : ((dtype == FoldDtype::F16) ? "w_f16" : "w_f32");
        throw std::runtime_error(
            std::string("SwiftLoRA: null ") + kind + " pointer for '" + mistral_weight_name + "'");
    }
    for (const auto& e : entries) {
        if (e.tp->out_dim != out_dim || e.tp->in_dim != in_dim) {
            throw std::runtime_error(
                "SwiftLoRA: dimension mismatch for '" + mistral_weight_name + "': adapter has [" +
                std::to_string(e.tp->out_dim) + ", " + std::to_string(e.tp->in_dim) +
                "], base weight has [" + std::to_string(out_dim) + ", " + std::to_string(in_dim) + "]");
        }
    }

    bool any_nonzero = false;
    for (const auto& e : entries) {
        if (e.scale != 0.0f) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) {
        return;
    }

    // On-demand CPU fallback dequantization for zero-expand INT8 device-staged targets.
    struct ResolvedFoldView {
        float scale = 0.0f;
        int rank = 0;
        const float* a = nullptr;
        const float* b = nullptr;
        bool b_transposed = false;
    };
    struct DequantScratch {
        std::vector<float> a;
        std::vector<float> b;
    };
    std::vector<DequantScratch> scratches;
    std::vector<ResolvedFoldView> views;
    views.reserve(entries.size());
    scratches.reserve(entries.size());
    for (const auto& e : entries) {
        if (e.scale == 0.0f) continue;
        ResolvedFoldView rv;
        rv.scale = e.scale;
        rv.rank = e.tp->rank;
        if (e.tp->a.empty() && e.tp->b.empty() && e.tp->int8_payload.valid()) {
            scratches.emplace_back();
            auto& sc = scratches.back();
            dequantize_payload_for_fold(e.tp->int8_payload, mistral_weight_name, sc.a, sc.b);
            rv.a = sc.a.data();
            rv.b = sc.b.data();
            rv.b_transposed = false;
        } else {
            rv.a = e.tp->a.data();
            rv.b = e.tp->b.data();
            rv.b_transposed = e.tp->b_transposed;
        }
        views.push_back(rv);
    }

    const int eff_threads = resolve_thread_count(out_dim, in_dim, num_threads);
    parallel_rows(out_dim, eff_threads, [&](int o) {
        std::vector<float> acc(static_cast<size_t>(in_dim), 0.0f);
        for (const auto& rv : views) {
            const float sc = rv.scale;
            const int rank = rv.rank;
            const bool b_t = rv.b_transposed;
            const size_t b_o_off = static_cast<size_t>(o) * static_cast<size_t>(rank);
            const size_t b_k_stride = static_cast<size_t>(out_dim);
            for (int k = 0; k < rank; ++k) {
                const float bv = b_t
                    ? rv.b[static_cast<size_t>(k) * b_k_stride + static_cast<size_t>(o)]
                    : rv.b[b_o_off + static_cast<size_t>(k)];
                const float sc_b = sc * bv;
                const float* a_row = rv.a + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
                for (int i = 0; i < in_dim; ++i) {
                    acc[static_cast<size_t>(i)] += sc_b * a_row[i];
                }
            }
        }
        const size_t row_off = static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        if (dtype == FoldDtype::BF16) {
            uint16_t* w_row = static_cast<uint16_t*>(dst_buf) + row_off;
            for (int i = 0; i < in_dim; ++i) {
                const float base = bf16_bits_to_f32(w_row[i]);
                w_row[i] = f32_to_bf16_bits(base + acc[static_cast<size_t>(i)]);
            }
        } else if (dtype == FoldDtype::F16) {
            uint16_t* w_row = static_cast<uint16_t*>(dst_buf) + row_off;
            for (int i = 0; i < in_dim; ++i) {
                const float base = fp16_bits_to_f32(w_row[i]);
                w_row[i] = f32_to_fp16_bits(base + acc[static_cast<size_t>(i)]);
            }
        } else {
            float* w_row = static_cast<float*>(dst_buf) + row_off;
            for (int i = 0; i < in_dim; ++i) {
                w_row[i] += acc[static_cast<size_t>(i)];
            }
        }
    });
}

SwiftLoRASpec parse_dir_and_scale(
    const std::string& tok,
    float default_scale,
    const char* flag_name)
{
    SwiftLoRASpec spec;
    spec.dir = tok;
    spec.scale = default_scale;

    const size_t colon = tok.rfind(':');
    if (colon != std::string::npos) {
        const bool is_drive_colon =
            (colon == 1 && std::isalpha(static_cast<unsigned char>(tok[0])) != 0);
        const std::string suffix = tok.substr(colon + 1);
        const bool suffix_has_sep =
            (suffix.find('/') != std::string::npos || suffix.find('\\') != std::string::npos);

        if (!is_drive_colon && !suffix_has_sep) {
            float parsed_scale = 0.0f;
            if (!try_parse_finite_float_exact(suffix, parsed_scale)) {
                throw std::runtime_error(
                    std::string("SwiftLoRA: invalid scale '") + suffix + "' in " + flag_name + " spec '" + tok + "'");
            }
            if (parsed_scale < 0.0f) {
                throw std::runtime_error(
                    std::string("SwiftLoRA: negative scale '") + suffix + "' in " + flag_name + " spec '" + tok + "'");
            }
            spec.dir = trim_ascii(tok.substr(0, colon));
            if (spec.dir.empty()) {
                throw std::runtime_error(
                    std::string("SwiftLoRA: missing adapter directory in ") + flag_name + " spec '" + tok + "'");
            }
            spec.scale = parsed_scale;
        }
    }
    return spec;
}

bool is_valid_adapter_name(const std::string& name) {
    if (name.empty()) return false;
    for (unsigned char ch : name) {
        if (std::isspace(ch) || ch == ':' || ch == ',' || ch == '=' || ch == '/' || ch == '\\') {
            return false;
        }
    }
    return true;
}

} // namespace

std::vector<SwiftLoRASpec> parse_lora_specs(
    const std::string& raw_spec,
    float default_scale)
{
    if (!std::isfinite(default_scale) || default_scale < 0.0f) {
        throw std::runtime_error("SwiftLoRA: default lora_scale must be finite and >= 0");
    }

    const std::string trimmed_all = trim_ascii(raw_spec);
    if (trimmed_all.empty()) {
        return {};
    }

    std::vector<SwiftLoRASpec> out;
    size_t start = 0;
    while (start <= trimmed_all.size()) {
        const size_t comma = trimmed_all.find(',', start);
        const std::string raw_tok = (comma == std::string::npos)
            ? trimmed_all.substr(start)
            : trimmed_all.substr(start, comma - start);
        const std::string tok = trim_ascii(raw_tok);
        if (tok.empty()) {
            throw std::runtime_error("SwiftLoRA: empty adapter entry in --lora spec '" + raw_spec + "'");
        }

        out.push_back(parse_dir_and_scale(tok, default_scale, "--lora"));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

bool try_parse_lora_phase_gate(const std::string& raw, uint8_t& out_gate) {
    std::string s = trim_ascii(raw);
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (s.rfind("phase=", 0) == 0) {
        s = trim_ascii(s.substr(6));
    }
    if (s == "all" || s == "both") {
        out_gate = 0u;
        return true;
    }
    if (s == "think" || s == "think_only" || s == "think-only" || s == "zone1") {
        out_gate = 1u;
        return true;
    }
    if (s == "answer" || s == "answer_only" || s == "answer-only" || s == "zone2") {
        out_gate = 2u;
        return true;
    }
    return false;
}

const char* lora_phase_gate_cstr(uint8_t gate) noexcept {
    switch (gate) {
        case 1u: return "think";
        case 2u: return "answer";
        case 0u:
        default: return "all";
    }
}

std::vector<NamedLoRASpec> parse_named_lora_specs(
    const std::string& raw_spec,
    float default_scale)
{
    if (!std::isfinite(default_scale) || default_scale < 0.0f) {
        throw std::runtime_error("SwiftLoRA: default runtime lora_scale must be finite and >= 0");
    }

    const std::string trimmed_all = trim_ascii(raw_spec);
    if (trimmed_all.empty()) {
        return {};
    }

    std::vector<NamedLoRASpec> out;
    std::unordered_map<std::string, bool> seen_names;
    size_t start = 0;
    while (start <= trimmed_all.size()) {
        const size_t comma = trimmed_all.find(',', start);
        const std::string raw_tok = (comma == std::string::npos)
            ? trimmed_all.substr(start)
            : trimmed_all.substr(start, comma - start);
        const std::string tok = trim_ascii(raw_tok);
        if (tok.empty()) {
            throw std::runtime_error("SwiftLoRA: empty adapter entry in --lora-runtime spec '" + raw_spec + "'");
        }

        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error(
                "SwiftLoRA: --lora-runtime entry '" + tok + "' must have format name=dir[:scale][:phase=all|think|answer]");
        }
        const std::string name = trim_ascii(tok.substr(0, eq));
        if (!is_valid_adapter_name(name)) {
            throw std::runtime_error(
                "SwiftLoRA: invalid runtime adapter name '" + name + "' in '" + tok + "'");
        }
        if (seen_names.count(name) > 0) {
            throw std::runtime_error(
                "SwiftLoRA: duplicate runtime adapter name '" + name + "' in --lora-runtime spec");
        }
        seen_names.emplace(name, true);

        std::string rhs = trim_ascii(tok.substr(eq + 1));
        if (rhs.empty()) {
            throw std::runtime_error(
                "SwiftLoRA: missing adapter directory for runtime adapter '" + name + "'");
        }

        // Optional trailing :phase=all|think|answer or shorthand :all|:think|:answer
        uint8_t phase_gate = 0u;
        const size_t last_colon = rhs.rfind(':');
        if (last_colon != std::string::npos) {
            const bool is_drive_colon =
                (last_colon == 1 && std::isalpha(static_cast<unsigned char>(rhs[0])) != 0);
            const std::string suffix = trim_ascii(rhs.substr(last_colon + 1));
            const bool suffix_has_sep =
                (suffix.find('/') != std::string::npos || suffix.find('\\') != std::string::npos);
            if (!is_drive_colon && !suffix_has_sep && !suffix.empty()) {
                std::string lower_suf = suffix;
                for (char& ch : lower_suf) {
                    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                uint8_t parsed_gate = 0u;
                if (try_parse_lora_phase_gate(suffix, parsed_gate)) {
                    phase_gate = parsed_gate;
                    rhs = trim_ascii(rhs.substr(0, last_colon));
                    if (rhs.empty()) {
                        throw std::runtime_error(
                            "SwiftLoRA: missing adapter directory for runtime adapter '" + name + "'");
                    }
                } else if (lower_suf.rfind("phase=", 0) == 0) {
                    throw std::runtime_error(
                        "SwiftLoRA: invalid phase gate '" + suffix + "' for runtime adapter '" + name +
                        "' (expected all, think, or answer)");
                }
            }
        }

        SwiftLoRASpec ds = parse_dir_and_scale(rhs, default_scale, "--lora-runtime");
        NamedLoRASpec ns;
        ns.name = name;
        ns.dir = std::move(ds.dir);
        ns.scale = ds.scale;
        ns.phase_gate = phase_gate;
        out.push_back(std::move(ns));

        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

std::string SwiftLoRAAdapter::canonicalize_target_key(
    const std::string& raw_base_key,
    const NemoChonkConfig& cfg,
    const std::unordered_map<std::string, std::string>* module_to_ckpt,
    bool allow_gdp)
{
    if (cfg.blocks.empty() && !cfg.hybrid_layer_pattern.empty()) {
        throw std::runtime_error("SwiftLoRA: NemoChonkConfig::parse_hybrid_pattern() must be called first");
    }

    std::string k = strip_prefix(raw_base_key, "base_model.model.");
    if (module_to_ckpt != nullptr) {
        auto it = module_to_ckpt->find(raw_base_key);
        if (it == module_to_ckpt->end()) {
            it = module_to_ckpt->find(k);
        }
        if (it != module_to_ckpt->end() && !it->second.empty()) {
            assert_not_forbidden_key(raw_base_key, it->second, allow_gdp);
            k = strip_prefix(it->second, "base_model.model.");
        }
    }

    assert_not_forbidden_key(raw_base_key, k, allow_gdp);

    const bool has_model_prefix = starts_with(k, "model.layers.");
    if (has_model_prefix) {
        k = strip_prefix(k, "model.");
    } else if (starts_with(k, "model.")) {
        k = strip_prefix(k, "model.");
    }

    if (!starts_with(k, "layers.")) {
        throw std::runtime_error(
            "SwiftLoRA: unsupported target key outside decoder layers: '" + raw_base_key + "'");
    }

    const std::string after_layers = k.substr(std::strlen("layers."));
    const size_t dot_pos = after_layers.find('.');
    if (dot_pos == std::string::npos) {
        throw std::runtime_error("SwiftLoRA: malformed layer key '" + raw_base_key + "'");
    }

    int idx = -1;
    if (!parse_nonneg_int(after_layers.substr(0, dot_pos), idx)) {
        throw std::runtime_error("SwiftLoRA: invalid layer index in '" + raw_base_key + "'");
    }
    std::string rest = strip_suffix(after_layers.substr(dot_pos + 1), ".weight");

    // PyTorch module paths (model.layers.{b}.mixer.*, model.layers.{b}.self_attn.*, model.layers.{b}.mlp.*)
    // index composite blocks [0 .. cfg.num_blocks - 1].
    const bool is_pytorch_block_path =
        has_model_prefix ||
        starts_with(rest, "mixer.") ||
        starts_with(rest, "self_attn.") ||
        starts_with(rest, "mlp.");

    if (is_pytorch_block_path) {
        if (idx < 0 || idx >= cfg.num_blocks) {
            throw std::runtime_error(
                "SwiftLoRA: block index " + std::to_string(idx) + " out of range [0, " +
                std::to_string(cfg.num_blocks) + ") for '" + raw_base_key + "'");
        }
        const NemoChonkBlockSpec& spec = cfg.blocks[static_cast<size_t>(idx)];

        if (starts_with(rest, "mixer.") || starts_with(rest, "self_attn.")) {
            const std::string proj = starts_with(rest, "mixer.")
                ? strip_prefix(rest, "mixer.")
                : strip_prefix(rest, "self_attn.");
            if (spec.is_gdp) {
                if (!allow_gdp) {
                    throw std::runtime_error(
                        "SwiftLoRA: forbidden LoRA target on GDP layer M (block " +
                        std::to_string(idx) + ", sublayer " + std::to_string(spec.mixer_sublayer_idx) +
                        "): '" + raw_base_key + "'");
                }
                std::string ckpt_proj;
                if (proj == "wq" || proj == "wk" || proj == "wv" || proj == "wo" || proj == "wo_gate") {
                    ckpt_proj = proj;
                } else if (proj == "o_proj") {
                    ckpt_proj = "wo";
                } else {
                    throw std::runtime_error(
                        "SwiftLoRA: unsupported GDP target '" + proj + "' in '" + raw_base_key + "'");
                }
                return "layers." + std::to_string(spec.mixer_sublayer_idx) + ".attention." + ckpt_proj + ".weight";
            }
            std::string ckpt_proj;
            if (proj == "wq" || proj == "wk" || proj == "wv" || proj == "wo") {
                ckpt_proj = proj;
            } else if (proj == "o_proj") {
                ckpt_proj = "wo";
            } else if (allow_gdp && (proj == "indexer.wq_b" || proj == "indexer.wk" ||
                                     proj == "idx_wq_b" || proj == "idx_wk")) {
                if (!spec.has_indexer) {
                    throw std::runtime_error(
                        "SwiftLoRA: indexer target on non-indexer block " +
                        std::to_string(idx) + ": '" + raw_base_key + "'");
                }
                ckpt_proj = (proj == "idx_wq_b" || proj == "indexer.wq_b")
                    ? "indexer.wq_b"
                    : "indexer.wk";
            } else {
                throw std::runtime_error(
                    "SwiftLoRA: unsupported attention target '" + proj + "' in '" + raw_base_key + "'");
            }
            return "layers." + std::to_string(spec.mixer_sublayer_idx) + ".attention." + ckpt_proj + ".weight";
        }

        if (starts_with(rest, "mlp.") || starts_with(rest, "ffn.")) {
            const std::string sub = starts_with(rest, "mlp.")
                ? strip_prefix(rest, "mlp.")
                : strip_prefix(rest, "ffn.");
            if (sub == "shared_experts.w1" || sub == "shared_experts.w2") {
                if (spec.ffn_type != FfnType::Moe) {
                    throw std::runtime_error(
                        "SwiftLoRA: shared_experts target on non-MoE block " +
                        std::to_string(idx) + ": '" + raw_base_key + "'");
                }
                return "layers." + std::to_string(spec.mixer_sublayer_idx) + "." + sub + ".weight";
            }
            if (sub == "routed_expert_down_proj" || sub == "routed_expert_up_proj") {
                if (spec.ffn_type != FfnType::Moe) {
                    throw std::runtime_error(
                        "SwiftLoRA: latent bridge target on non-MoE block " +
                        std::to_string(idx) + ": '" + raw_base_key + "'");
                }
                return "layers." + std::to_string(spec.mixer_sublayer_idx) + "." + sub + ".weight";
            }
            if (sub == "w1" || sub == "w2" || sub == "ffn.w1" || sub == "ffn.w2") {
                if (spec.ffn_type != FfnType::Dense || spec.ffn_sublayer_idx < 0) {
                    throw std::runtime_error(
                        "SwiftLoRA: dense FFN target on non-dense block " +
                        std::to_string(idx) + ": '" + raw_base_key + "'");
                }
                const std::string leaf = ends_with(sub, "w1") ? "w1" : "w2";
                return "layers." + std::to_string(spec.ffn_sublayer_idx) + ".ffn.ffn." + leaf + ".weight";
            }
            throw std::runtime_error(
                "SwiftLoRA: unsupported FFN target '" + sub + "' in '" + raw_base_key + "'");
        }

        throw std::runtime_error(
            "SwiftLoRA: unsupported PyTorch module path '" + raw_base_key + "'");
    }

    // Mistral-5 checkpoint sublayer path (layers.{L}.*)
    const int sublayer_idx = idx;
    const int block_idx = cfg.block_for_sublayer(sublayer_idx);
    if (block_idx < 0 || block_idx >= cfg.num_blocks) {
        throw std::runtime_error(
            "SwiftLoRA: sublayer index " + std::to_string(sublayer_idx) + " out of range [0, " +
            std::to_string(cfg.n_sublayers) + ") for '" + raw_base_key + "'");
    }
    const NemoChonkBlockSpec& spec = cfg.blocks[static_cast<size_t>(block_idx)];

    if (starts_with(rest, "attention.")) {
        if (sublayer_idx != spec.mixer_sublayer_idx) {
            throw std::runtime_error(
                "SwiftLoRA: attention target on non-mixer sublayer " +
                std::to_string(sublayer_idx) + ": '" + raw_base_key + "'");
        }
        const std::string proj = strip_prefix(rest, "attention.");
        if (spec.is_gdp) {
            if (!allow_gdp) {
                throw std::runtime_error(
                    "SwiftLoRA: forbidden LoRA target on GDP layer M (sublayer " +
                    std::to_string(sublayer_idx) + "): '" + raw_base_key + "'");
            }
            if (proj == "wq" || proj == "wk" || proj == "wv" || proj == "wo" || proj == "wo_gate") {
                return "layers." + std::to_string(sublayer_idx) + ".attention." + proj + ".weight";
            }
            if (proj == "o_proj") {
                return "layers." + std::to_string(sublayer_idx) + ".attention.wo.weight";
            }
            throw std::runtime_error(
                "SwiftLoRA: unsupported GDP attention weight '" + proj + "' in '" + raw_base_key + "'");
        }
        if (proj == "wq" || proj == "wk" || proj == "wv" || proj == "wo") {
            return "layers." + std::to_string(sublayer_idx) + ".attention." + proj + ".weight";
        }
        if (proj == "o_proj") {
            return "layers." + std::to_string(sublayer_idx) + ".attention.wo.weight";
        }
        if (allow_gdp && (proj == "indexer.wq_b" || proj == "indexer.wk" ||
                          proj == "idx_wq_b" || proj == "idx_wk")) {
            if (!spec.has_indexer) {
                throw std::runtime_error(
                    "SwiftLoRA: indexer target on non-indexer sublayer " +
                    std::to_string(sublayer_idx) + ": '" + raw_base_key + "'");
            }
            const std::string canon_proj = (proj == "idx_wq_b" || proj == "indexer.wq_b")
                ? "indexer.wq_b"
                : "indexer.wk";
            return "layers." + std::to_string(sublayer_idx) + ".attention." + canon_proj + ".weight";
        }
        throw std::runtime_error(
            "SwiftLoRA: unsupported attention weight '" + proj + "' in '" + raw_base_key + "'");
    }

    if (rest == "shared_experts.w1" || rest == "shared_experts.w2" ||
        rest == "feed_forward.shared_experts.w1" || rest == "feed_forward.shared_experts.w2") {
        if (spec.ffn_type != FfnType::Moe) {
            throw std::runtime_error(
                "SwiftLoRA: shared_experts target on non-MoE sublayer " +
                std::to_string(sublayer_idx) + ": '" + raw_base_key + "'");
        }
        const std::string leaf = ends_with(rest, "w1") ? "shared_experts.w1" : "shared_experts.w2";
        return "layers." + std::to_string(sublayer_idx) + "." + leaf + ".weight";
    }

    if (rest == "routed_expert_down_proj" || rest == "routed_expert_up_proj" ||
        rest == "feed_forward.routed_expert_down_proj" || rest == "feed_forward.routed_expert_up_proj") {
        if (spec.ffn_type != FfnType::Moe) {
            throw std::runtime_error(
                "SwiftLoRA: latent bridge target on non-MoE sublayer " +
                std::to_string(sublayer_idx) + ": '" + raw_base_key + "'");
        }
        const std::string leaf = ends_with(rest, "down_proj")
            ? "routed_expert_down_proj"
            : "routed_expert_up_proj";
        return "layers." + std::to_string(sublayer_idx) + "." + leaf + ".weight";
    }

    if (rest == "ffn.ffn.w1" || rest == "ffn.ffn.w2" ||
        rest == "feed_forward.w1" || rest == "feed_forward.w2" ||
        rest == "ffn.w1" || rest == "ffn.w2") {
        if (spec.ffn_type != FfnType::Dense || sublayer_idx != spec.ffn_sublayer_idx) {
            throw std::runtime_error(
                "SwiftLoRA: dense FFN target on non-dense sublayer " +
                std::to_string(sublayer_idx) + ": '" + raw_base_key + "'");
        }
        const std::string leaf = ends_with(rest, "w1") ? "w1" : "w2";
        return "layers." + std::to_string(sublayer_idx) + ".ffn.ffn." + leaf + ".weight";
    }

    throw std::runtime_error(
        "SwiftLoRA: unsupported target tensor '" + raw_base_key + "'");
}

SwiftLoRAAdapter::SwiftLoRAAdapter(SwiftLoRAAdapter&& other) noexcept {
    std::lock_guard<std::mutex> lk(other.applied_mtx_);
    r = other.r;
    alpha = other.alpha;
    use_rslora = other.use_rslora;
    user_scale = other.user_scale;
    effective_scale = other.effective_scale;
    is_int8_quantized = other.is_int8_quantized;
    device_int8_staged = other.device_int8_staged;
    is_mixed_rank = other.is_mixed_rank;
    targets_ = std::move(other.targets_);
    index_by_name_ = std::move(other.index_by_name_);
    applied_flags_ = std::move(other.applied_flags_);
}

SwiftLoRAAdapter& SwiftLoRAAdapter::operator=(SwiftLoRAAdapter&& other) noexcept {
    if (this != &other) {
        std::scoped_lock lk(applied_mtx_, other.applied_mtx_);
        r = other.r;
        alpha = other.alpha;
        use_rslora = other.use_rslora;
        user_scale = other.user_scale;
        effective_scale = other.effective_scale;
        is_int8_quantized = other.is_int8_quantized;
        device_int8_staged = other.device_int8_staged;
        is_mixed_rank = other.is_mixed_rank;
        targets_ = std::move(other.targets_);
        index_by_name_ = std::move(other.index_by_name_);
        applied_flags_ = std::move(other.applied_flags_);
    }
    return *this;
}

void SwiftLoRAAdapter::clear() {
    r = 0;
    alpha = 0.0f;
    use_rslora = true;
    user_scale = 1.0f;
    effective_scale = 0.0f;
    is_int8_quantized = false;
    device_int8_staged = false;
    is_mixed_rank = false;
    targets_.clear();
    index_by_name_.clear();
    applied_flags_.clear();
}

void SwiftLoRAAdapter::load(
    const std::string& adapter_dir,
    const NemoChonkConfig& cfg,
    float user_lora_scale,
    bool allow_gdp)
{
    clear();

    if (!std::isfinite(user_lora_scale) || user_lora_scale < 0.0f) {
        throw std::runtime_error("SwiftLoRA: lora_scale must be finite and >= 0");
    }

    const bool prefer_int8 = lora_int8::parse_prefer_int8_env_value(
        hf::env::get("NEFON_LORA_PREFER_INT8"));
    lora_int8::ResolvedAdapterPaths resolved;
    std::string resolve_err;
    if (!lora_int8::resolve_adapter_weights_path(fs::path(adapter_dir), prefer_int8, resolved, &resolve_err)) {
        throw std::runtime_error("SwiftLoRA: " + resolve_err);
    }

    const fs::path& ad_path = resolved.config_dir;
    fs::path cfg_path = ad_path / "swift_lora_config.json";
    if (!fs::is_regular_file(cfg_path)) {
        cfg_path = ad_path / "adapter_config.json";
    }
    if (!fs::is_regular_file(cfg_path)) {
        throw std::runtime_error(
            "SwiftLoRA: neither swift_lora_config.json nor adapter_config.json found in '" +
            ad_path.string() + "'");
    }

    nlohmann::json acfg;
    {
        std::ifstream ifs(cfg_path);
        if (!ifs.is_open()) {
            throw std::runtime_error("SwiftLoRA: failed to open config '" + cfg_path.string() + "'");
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        acfg = nlohmann::json::parse(ss.str());
    }

    if (acfg.value("use_dora", false)) {
        throw std::runtime_error("SwiftLoRA: DoRA adapters (use_dora=true) are not supported");
    }

    if (!acfg.contains("r") || !acfg["r"].is_number_integer()) {
        throw std::runtime_error("SwiftLoRA: config missing integer rank 'r'");
    }
    const int config_r = acfg["r"].get<int>();
    r = config_r;
    if (r <= 0 || r > 512) {
        throw std::runtime_error("SwiftLoRA: invalid rank r=" + std::to_string(r) + " (expected 1..512)");
    }

    if (acfg.contains("alpha") && acfg["alpha"].is_number()) {
        alpha = acfg["alpha"].get<float>();
    } else if (acfg.contains("lora_alpha") && acfg["lora_alpha"].is_number()) {
        alpha = acfg["lora_alpha"].get<float>();
    } else {
        alpha = static_cast<float>(r);
    }
    if (!std::isfinite(alpha) || alpha < 0.0f) {
        throw std::runtime_error("SwiftLoRA: invalid alpha in config");
    }

    bool has_top_scaling = false;
    float top_scaling = 0.0f;
    if (acfg.contains("scaling") && acfg["scaling"].is_number()) {
        top_scaling = acfg["scaling"].get<float>();
        if (!std::isfinite(top_scaling) || top_scaling < 0.0f) {
            throw std::runtime_error("SwiftLoRA: invalid scaling in config");
        }
        has_top_scaling = true;
    }

    use_rslora = acfg.value("use_rslora", false);
    user_scale = user_lora_scale;
    const double base_scale = has_top_scaling
        ? static_cast<double>(top_scaling)
        : (use_rslora
               ? (static_cast<double>(alpha) / std::sqrt(static_cast<double>(r)))
               : (static_cast<double>(alpha) / static_cast<double>(r)));
    effective_scale = static_cast<float>(base_scale * static_cast<double>(user_scale));

    std::unordered_map<std::string, std::string> module_to_ckpt;
    if (acfg.contains("module_to_ckpt") && acfg["module_to_ckpt"].is_object()) {
        for (auto it = acfg["module_to_ckpt"].begin(); it != acfg["module_to_ckpt"].end(); ++it) {
            if (it.value().is_string()) {
                module_to_ckpt.emplace(it.key(), it.value().get<std::string>());
            }
        }
    }

    // Optional per-module metadata overrides (mixed-rank adapters such as Core v7++ Slot 1:
    // 128 x r=40 rsLoRA modules + 24 x r=8 standard LoRA DSA qkv modules).
    struct ModuleMetaOverride {
        bool has_r = false;
        int r = 0;
        bool has_alpha = false;
        float alpha = 0.0f;
        bool has_use_rslora = false;
        bool use_rslora = false;
        bool has_scaling = false;
        float scaling = 0.0f;
    };
    std::unordered_map<std::string, ModuleMetaOverride> meta_by_canon;
    const auto* mod_map_ptr = module_to_ckpt.empty() ? nullptr : &module_to_ckpt;
    if (acfg.contains("adapter_meta") && acfg["adapter_meta"].is_object()) {
        const auto& ameta = acfg["adapter_meta"];
        meta_by_canon.reserve(ameta.size());
        for (auto it = ameta.begin(); it != ameta.end(); ++it) {
            if (!it.value().is_object()) continue;
            const auto& mv = it.value();
            ModuleMetaOverride mo;
            if (mv.contains("r") && mv["r"].is_number_integer()) {
                const int mr = mv["r"].get<int>();
                if (mr >= 1 && mr <= 512) {
                    mo.has_r = true;
                    mo.r = mr;
                }
            }
            if (mv.contains("alpha") && mv["alpha"].is_number()) {
                const float ma = mv["alpha"].get<float>();
                if (!std::isfinite(ma) || ma < 0.0f) {
                    throw std::runtime_error(
                        "SwiftLoRA: invalid adapter_meta alpha for '" + it.key() + "'");
                }
                mo.has_alpha = true;
                mo.alpha = ma;
            } else if (mv.contains("lora_alpha") && mv["lora_alpha"].is_number()) {
                const float ma = mv["lora_alpha"].get<float>();
                if (!std::isfinite(ma) || ma < 0.0f) {
                    throw std::runtime_error(
                        "SwiftLoRA: invalid adapter_meta lora_alpha for '" + it.key() + "'");
                }
                mo.has_alpha = true;
                mo.alpha = ma;
            }
            if (mv.contains("use_rslora") && mv["use_rslora"].is_boolean()) {
                mo.has_use_rslora = true;
                mo.use_rslora = mv["use_rslora"].get<bool>();
            }
            if (mv.contains("scaling") && mv["scaling"].is_number()) {
                const float ms = mv["scaling"].get<float>();
                if (!std::isfinite(ms) || ms < 0.0f) {
                    throw std::runtime_error(
                        "SwiftLoRA: invalid adapter_meta scaling for '" + it.key() + "'");
                }
                mo.has_scaling = true;
                mo.scaling = ms;
            }
            std::string canon_meta;
            try {
                canon_meta = canonicalize_target_key(it.key(), cfg, mod_map_ptr, allow_gdp);
            } catch (const std::exception&) {
                // Ignore extra metadata entries for modules not present in this export.
                canon_meta.clear();
            }
            if (!canon_meta.empty()) {
                meta_by_canon[canon_meta] = mo;
            }
        }
    }

    auto resolve_module_scale = [&](const std::string& canon, int r_mod) -> float {
        double mod_base = 0.0;
        const auto mit = meta_by_canon.find(canon);
        if (mit != meta_by_canon.end()) {
            const ModuleMetaOverride& mo = mit->second;
            if (mo.has_scaling) {
                mod_base = static_cast<double>(mo.scaling);
            } else {
                const float mod_alpha = mo.has_alpha ? mo.alpha : alpha;
                const bool mod_rslora = mo.has_use_rslora ? mo.use_rslora : use_rslora;
                mod_base = mod_rslora
                    ? (static_cast<double>(mod_alpha) / std::sqrt(static_cast<double>(r_mod)))
                    : (static_cast<double>(mod_alpha) / static_cast<double>(r_mod));
            }
        } else if (has_top_scaling) {
            mod_base = static_cast<double>(top_scaling);
        } else {
            mod_base = use_rslora
                ? (static_cast<double>(alpha) / std::sqrt(static_cast<double>(r_mod)))
                : (static_cast<double>(alpha) / static_cast<double>(r_mod));
        }
        return static_cast<float>(mod_base * static_cast<double>(user_scale));
    };

    const fs::path& weights_path = resolved.weights_path;
    const bool transpose_b = lora_coalesced_mtiled_enabled();
    int min_rank_seen = 0;
    int max_rank_seen = 0;
    auto record_module_rank = [&](int r_mod) {
        if (min_rank_seen == 0 || r_mod < min_rank_seen) min_rank_seen = r_mod;
        if (r_mod > max_rank_seen) max_rank_seen = r_mod;
        r = std::max(r, r_mod);
    };
    auto push_target = [&](const std::string& canon, int out_dim, int in_dim,
                           int r_mod, float mod_scale,
                           std::vector<float>&& a_vec, std::vector<float>&& b_vec) {
        TargetPair tp;
        tp.mistral_weight_name = canon;
        tp.out_dim = out_dim;
        tp.in_dim = in_dim;
        tp.rank = r_mod;
        tp.scale = mod_scale;
        tp.a = std::move(a_vec);
        if (transpose_b) {
            std::vector<float> b_t(b_vec.size());
            const size_t out_sz = static_cast<size_t>(out_dim);
            const size_t r_sz = static_cast<size_t>(r_mod);
            for (int o = 0; o < out_dim; ++o) {
                const size_t src_row = static_cast<size_t>(o) * r_sz;
                for (int k = 0; k < r_mod; ++k) {
                    b_t[static_cast<size_t>(k) * out_sz + static_cast<size_t>(o)] =
                        b_vec[src_row + static_cast<size_t>(k)];
                }
            }
            tp.b = std::move(b_t);
            tp.b_transposed = true;
        } else {
            tp.b = std::move(b_vec);
            tp.b_transposed = false;
        }
        record_module_rank(r_mod);
        const size_t idx = targets_.size();
        index_by_name_.emplace(tp.mistral_weight_name, idx);
        targets_.push_back(std::move(tp));
    };

    CpuSafetensorsFile sf;
    sf.open(weights_path.string());

    // Auto-detect nemochonk_lora_int8_v1 packed adapters from safetensors header.
    lora_int8::SafetensorsHeaderView i8_hdr;
    std::string i8_err;
    const bool parsed_i8_hdr = lora_int8::parse_safetensors_header(
        static_cast<const uint8_t*>(sf.addr), sf.size, i8_hdr, &i8_err);
    if (!parsed_i8_hdr && resolved.is_int8_filename) {
        throw std::runtime_error(
            "SwiftLoRA: invalid INT8 safetensors file '" + weights_path.string() + "': " + i8_err);
    }

    if (parsed_i8_hdr && (lora_int8::is_int8_adapter_header(i8_hdr) || resolved.is_int8_filename)) {
        const bool device_int8 = parse_lora_int8_device_env();
        const bool wht_rot = header_wht_rotated_flag(i8_hdr);

        lora_int8::ParsedInt8Adapter parsed;
        lora_int8::SchemaValidationOptions vopts;
        vopts.require_schema_metadata = false;
        // When NEFON_LORA_INT8_DEVICE=0 (default), keep validation 100% identical to W7-5.
        vopts.allow_lowp_scales = device_int8;
        vopts.allow_group_scales = device_int8;
        vopts.allow_passthrough = true;
        if (!lora_int8::validate_int8_adapter_header(i8_hdr, parsed, vopts, &i8_err)) {
            throw std::runtime_error(
                "SwiftLoRA: invalid INT8 adapter '" + weights_path.string() + "': " + i8_err);
        }

        const auto* mod_map = module_to_ckpt.empty() ? nullptr : &module_to_ckpt;
        int64_t cold_ranks_max = 0;
        int64_t protected_ranks_max = 0;
        targets_.reserve(parsed.modules.size());

        for (const auto& mv : parsed.modules) {
            if (mv.rank < 1 || mv.rank > 512) {
                throw std::runtime_error(
                    "SwiftLoRA: invalid INT8 rank for '" + mv.module_name + "': got r=" +
                    std::to_string(mv.rank) + " (expected 1..512, config r=" + std::to_string(config_r) + ")");
            }
            const int r_mod = static_cast<int>(mv.rank);
            const std::string canon = canonicalize_target_key(mv.stem, cfg, mod_map, allow_gdp);
            if (index_by_name_.find(canon) != index_by_name_.end()) {
                throw std::runtime_error("SwiftLoRA: duplicate INT8 target for '" + canon + "'");
            }
            const float mod_scale = resolve_module_scale(canon, r_mod);
            cold_ranks_max = std::max(cold_ranks_max, mv.int8_ranks);
            protected_ranks_max = std::max(protected_ranks_max, mv.bf16_ranks);

            if (device_int8) {
                // Zero-expand native INT8 device-ready staging: keep a/b empty!
                TargetPair tp;
                tp.mistral_weight_name = canon;
                tp.out_dim = static_cast<int>(mv.d_out);
                tp.in_dim = static_cast<int>(mv.d_in);
                tp.rank = r_mod;
                tp.scale = mod_scale;
                tp.b_transposed = false;
                tp.int8_payload = stage_packed_module_int8(mv, wht_rot);
                record_module_rank(r_mod);
                const size_t idx = targets_.size();
                index_by_name_.emplace(tp.mistral_weight_name, idx);
                targets_.push_back(std::move(tp));
            } else {
                std::vector<float> a_vec;
                std::vector<float> b_vec;
                if (!lora_int8::dequantize_packed_module(mv, a_vec, b_vec, &i8_err)) {
                    throw std::runtime_error(
                        "SwiftLoRA: failed to dequantize INT8 module '" + mv.module_name + "': " + i8_err);
                }
                push_target(canon, static_cast<int>(mv.d_out), static_cast<int>(mv.d_in),
                            r_mod, mod_scale, std::move(a_vec), std::move(b_vec));
            }
        }

        is_int8_quantized = true;
        device_int8_staged = device_int8;
        is_mixed_rank = !targets_.empty() &&
                        (min_rank_seen != max_rank_seen || max_rank_seen != config_r);
        applied_flags_.assign(targets_.size(), 0);

        const std::string_view sch = lora_int8::scheme_name(parsed.scheme);
        const std::string_view baxis = lora_int8::b_scale_axis_name(parsed.b_scale_axis);
        const double saved_mib = parsed.savings.saved_mib();
        const double saved_pct = parsed.savings.total_reduction() * 100.0;
        std::fprintf(
            stderr,
            "[nemochonk-lora] Loaded INT8 adapter '%s' (scheme=%.*s, cold_ranks=%lld, "
            "protected_ranks=%lld, b_scale_axis=%.*s, device_int8=%d, modules=%zu, disk_saved=%.2f MiB / %.1f%%, "
            "packed=%.2f MiB vs bf16_ref=%.2f MiB)\n",
            weights_path.string().c_str(),
            static_cast<int>(sch.size()), sch.data(),
            static_cast<long long>(cold_ranks_max),
            static_cast<long long>(protected_ranks_max),
            static_cast<int>(baxis.size()), baxis.data(),
            device_int8 ? 1 : 0,
            targets_.size(),
            saved_mib,
            saved_pct,
            parsed.savings.packed_total_mib(),
            parsed.savings.bf16_reference_mib());
        return;
    }

    struct PendingPair {
        std::string canonical_name;
        std::string key_a;
        std::string key_b;
    };
    std::vector<std::string> pair_order;
    std::unordered_map<std::string, PendingPair> pending;

    for (const std::string& full_k : sf.ordered_keys) {
        size_t pos = std::string::npos;
        bool is_a = false;
        if (ends_with(full_k, ".lora_A")) {
            pos = full_k.size() - std::strlen(".lora_A");
            is_a = true;
        } else if ((pos = full_k.find(".lora_A.")) != std::string::npos) {
            is_a = true;
        } else if (ends_with(full_k, ".lora_B")) {
            pos = full_k.size() - std::strlen(".lora_B");
            is_a = false;
        } else if ((pos = full_k.find(".lora_B.")) != std::string::npos) {
            is_a = false;
        } else {
            assert_not_forbidden_key(full_k, full_k, allow_gdp);
            throw std::runtime_error(
                "SwiftLoRA: unexpected tensor key without .lora_A/.lora_B suffix: '" + full_k + "'");
        }

        const std::string raw_base = full_k.substr(0, pos);
        const std::string canon = canonicalize_target_key(
            raw_base, cfg, module_to_ckpt.empty() ? nullptr : &module_to_ckpt, allow_gdp);

        auto& p = pending[canon];
        if (p.canonical_name.empty()) {
            p.canonical_name = canon;
            pair_order.push_back(canon);
        }
        if (is_a) {
            if (!p.key_a.empty()) {
                throw std::runtime_error("SwiftLoRA: duplicate lora_A for '" + canon + "'");
            }
            p.key_a = full_k;
        } else {
            if (!p.key_b.empty()) {
                throw std::runtime_error("SwiftLoRA: duplicate lora_B for '" + canon + "'");
            }
            p.key_b = full_k;
        }
    }

    if (pair_order.empty()) {
        throw std::runtime_error(
            "SwiftLoRA: adapter_model.safetensors contains 0 LoRA pairs in '" + adapter_dir + "'");
    }

    targets_.reserve(pair_order.size());
    for (const std::string& canon : pair_order) {
        const auto& p = pending.at(canon);
        if (p.key_a.empty() || p.key_b.empty()) {
            throw std::runtime_error(
                "SwiftLoRA: incomplete LoRA pair for '" + canon + "' (A='" +
                p.key_a + "', B='" + p.key_b + "')");
        }

        const auto& ea = sf.entries.at(p.key_a);
        const auto& eb = sf.entries.at(p.key_b);
        int ra = 0, in_dim = 0, out_dim = 0, rb = 0;
        std::vector<float> a_vec = decode_tensor_f32(p.key_a, ea, sf.raw_ptr(ea), ra, in_dim);
        std::vector<float> b_vec = decode_tensor_f32(p.key_b, eb, sf.raw_ptr(eb), out_dim, rb);

        if (ra != rb || ra < 1 || ra > 512) {
            throw std::runtime_error(
                "SwiftLoRA: rank mismatch for '" + canon + "': A has r=" + std::to_string(ra) +
                ", B has r=" + std::to_string(rb) + " (expected matching 1 <= r <= 512, config r=" +
                std::to_string(config_r) + ")");
        }
        const int r_mod = ra;
        const float mod_scale = resolve_module_scale(canon, r_mod);

        push_target(canon, out_dim, in_dim, r_mod, mod_scale, std::move(a_vec), std::move(b_vec));
    }

    is_mixed_rank = !targets_.empty() &&
                    (min_rank_seen != max_rank_seen || max_rank_seen != config_r);
    applied_flags_.assign(targets_.size(), 0);
}

void SwiftLoRAAdapter::quantize_loaded_targets_to_int8(bool group128) {
    std::vector<TargetPair::Int8Payload> staged(targets_.size());
    for (size_t i = 0; i < targets_.size(); ++i) {
        auto& tp = targets_[i];
        if (tp.int8_payload.valid()) {
            if (!tp.int8_payload.wht_rotated) continue;   // native plain per-rank payload: already this layout
            // W59B: a WHT-rotated K1s payload is NOT plain [rank, in] / [out, rank] data; the AUTO_INT8 kernels
            // would read scrambled weights (its scales are still flagged PerRank, so the caller's pre-check
            // cannot tell). Recover the exact FP32 A/B (the fold dequantizer undoes the rotation) and fall
            // through to the plain per-rank quantization below.
            dequantize_payload_for_fold(tp.int8_payload, tp.mistral_weight_name, tp.a, tp.b);
            tp.b_transposed = false;                      // the fold dequantizer writes B as [out_dim, rank]
            tp.int8_payload = TargetPair::Int8Payload{};
        }
        const auto finite = [](float x) { return std::isfinite(x); };
        if (tp.rank <= 0 || tp.in_dim <= 0 || tp.out_dim <= 0 ||
            tp.a.size() != static_cast<size_t>(tp.rank) * tp.in_dim ||
            tp.b.size() != static_cast<size_t>(tp.rank) * tp.out_dim ||
            !finite(tp.scale) || !std::all_of(tp.a.begin(), tp.a.end(), finite) ||
            !std::all_of(tp.b.begin(), tp.b.end(), finite)) {
            throw std::runtime_error("SwiftLoRA: invalid auto-INT8 target '" + tp.mistral_weight_name + "'");
        }

        auto& payload = staged[i];
        payload.rank = payload.int8_ranks = tp.rank;
        payload.in_dim = tp.in_dim;
        payload.out_dim = tp.out_dim;
        payload.a_q8.resize(tp.a.size());
        payload.b_q8.resize(tp.b.size());
        payload.a_scales_f32.resize(tp.rank);
        payload.b_scales_f32.resize(tp.rank);
        payload.a_scales_f16.resize(tp.rank);
        payload.b_scales_f16.resize(tp.rank);
        // W60A: optional FP32 scale per 128-wide slice. One amax per 128 elements instead of per whole row
        // (3072..12288) is ~+2.2 dB on the real Slot-1 tensors; the per-rank scales become identity so the
        // engine's b_sc_eff carries only the module scale.
        const int grp = group128 ? 128 : 0;
        const int a_ng = (grp > 0) ? ((tp.in_dim + grp - 1) / grp) : 0;
        const int b_ng = (grp > 0) ? ((tp.out_dim + grp - 1) / grp) : 0;
        if (grp > 0) {
            payload.scale_group = grp;
            payload.b_scale_mode = TargetPair::Int8BScaleMode::PerRankGroup128;
            payload.a_group_scales_f32.assign(static_cast<size_t>(tp.rank) * static_cast<size_t>(a_ng), 0.0f);
            payload.b_group_scales_f32.assign(static_cast<size_t>(tp.rank) * static_cast<size_t>(b_ng), 0.0f);
        }
        std::vector<float> b_column(tp.out_dim);
        std::vector<int8_t> b_quantized(tp.out_dim);
        for (int k = 0; k < tp.rank; ++k) {
            const size_t a_offset = static_cast<size_t>(k) * tp.in_dim;
            const size_t bt_offset = static_cast<size_t>(k) * tp.out_dim;
            float a_scale = 1.0f;
            float b_scale = 1.0f;
            if (grp == 0) {
                a_scale = lora_int8::quantize_slice_sym_i8(
                    tp.a.data() + a_offset, payload.a_q8.data() + a_offset, tp.in_dim);
            } else {
                for (int g = 0; g < a_ng; ++g) {
                    const int i0 = g * grp;
                    const int n = std::min(grp, tp.in_dim - i0);
                    payload.a_group_scales_f32[static_cast<size_t>(k) * static_cast<size_t>(a_ng) + static_cast<size_t>(g)] =
                        lora_int8::quantize_slice_sym_i8(tp.a.data() + a_offset + static_cast<size_t>(i0),
                                                         payload.a_q8.data() + a_offset + static_cast<size_t>(i0), n);
                }
            }
            for (int o = 0; o < tp.out_dim; ++o) {
                b_column[o] = tp.b[tp.b_transposed ? bt_offset + o : static_cast<size_t>(o) * tp.rank + k];
            }
            if (grp == 0) {
                b_scale = lora_int8::quantize_slice_sym_i8(
                    b_column.data(), b_quantized.data(), tp.out_dim);
            } else {
                for (int g = 0; g < b_ng; ++g) {
                    const int o0 = g * grp;
                    const int n = std::min(grp, tp.out_dim - o0);
                    payload.b_group_scales_f32[static_cast<size_t>(k) * static_cast<size_t>(b_ng) + static_cast<size_t>(g)] =
                        lora_int8::quantize_slice_sym_i8(b_column.data() + o0, b_quantized.data() + o0, n);
                }
            }
            for (int o = 0; o < tp.out_dim; ++o) {
                payload.b_q8[static_cast<size_t>(o) * tp.rank + k] = b_quantized[o];
            }
            payload.a_scales_f32[k] = a_scale;
            payload.b_scales_f32[k] = b_scale;
            payload.a_scales_f16[k] = lora_int8::f32_to_f16_bits_clamped(a_scale);
            payload.b_scales_f16[k] = lora_int8::f32_to_f16_bits_clamped(b_scale);
        }
        payload.populated = true;
    }

    for (size_t i = 0; i < targets_.size(); ++i) {
        if (!staged[i].populated) continue;
        auto& tp = targets_[i];
        tp.int8_payload = std::move(staged[i]);
        std::vector<float>().swap(tp.a);
        std::vector<float>().swap(tp.b);
        tp.b_transposed = false;
    }
    if (!targets_.empty()) {
        is_int8_quantized = true;
        device_int8_staged = true;
    }
}

bool SwiftLoRAAdapter::has_target(const std::string& mistral_weight_name) const {
    return index_by_name_.find(mistral_weight_name) != index_by_name_.end();
}

const SwiftLoRAAdapter::TargetPair* SwiftLoRAAdapter::find_target(
    const std::string& mistral_weight_name) const
{
    auto it = index_by_name_.find(mistral_weight_name);
    if (it == index_by_name_.end()) return nullptr;
    return &targets_[it->second];
}

void SwiftLoRAAdapter::mark_applied(size_t idx) const {
    std::lock_guard<std::mutex> lk(applied_mtx_);
    if (idx < applied_flags_.size()) {
        applied_flags_[idx] = 1;
    }
}

size_t SwiftLoRAAdapter::applied_count() const {
    std::lock_guard<std::mutex> lk(applied_mtx_);
    size_t cnt = 0;
    for (uint8_t f : applied_flags_) {
        if (f != 0) ++cnt;
    }
    return cnt;
}

std::vector<std::string> SwiftLoRAAdapter::unconsumed_targets() const {
    std::lock_guard<std::mutex> lk(applied_mtx_);
    std::vector<std::string> missing;
    for (size_t i = 0; i < targets_.size(); ++i) {
        if (i >= applied_flags_.size() || applied_flags_[i] == 0) {
            missing.push_back(targets_[i].mistral_weight_name);
        }
    }
    return missing;
}

void SwiftLoRAAdapter::verify_all_applied() const {
    const std::vector<std::string> missing = unconsumed_targets();
    if (!missing.empty()) {
        std::ostringstream oss;
        oss << "SwiftLoRA: " << missing.size() << "/" << targets_.size()
            << " adapter target(s) were not applied to any base weight (first unconsumed: ";
        const size_t show = std::min<size_t>(missing.size(), 5);
        for (size_t i = 0; i < show; ++i) {
            if (i > 0) oss << ", ";
            oss << "'" << missing[i] << "'";
        }
        if (missing.size() > show) {
            oss << ", ...";
        }
        oss << ")";
        throw std::runtime_error(oss.str());
    }
}

bool SwiftLoRAAdapter::fold_into_bf16(
    const std::string& mistral_weight_name,
    uint16_t* w_bf16,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    auto it = index_by_name_.find(mistral_weight_name);
    if (it == index_by_name_.end()) {
        return false;
    }
    const size_t tidx = it->second;
    std::vector<FoldEntry> entries{{targets_[tidx].scale, &targets_[tidx]}};
    fold_entries_into_buffer(
        mistral_weight_name, entries, FoldDtype::BF16, w_bf16, out_dim, in_dim, num_threads);
    mark_applied(tidx);
    return true;
}

bool SwiftLoRAAdapter::fold_into_f16(
    const std::string& mistral_weight_name,
    uint16_t* w_f16,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    auto it = index_by_name_.find(mistral_weight_name);
    if (it == index_by_name_.end()) {
        return false;
    }
    const size_t tidx = it->second;
    std::vector<FoldEntry> entries{{targets_[tidx].scale, &targets_[tidx]}};
    fold_entries_into_buffer(
        mistral_weight_name, entries, FoldDtype::F16, w_f16, out_dim, in_dim, num_threads);
    mark_applied(tidx);
    return true;
}

bool SwiftLoRAAdapter::fold_into_f32(
    const std::string& mistral_weight_name,
    float* w_f32,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    auto it = index_by_name_.find(mistral_weight_name);
    if (it == index_by_name_.end()) {
        return false;
    }
    const size_t tidx = it->second;
    std::vector<FoldEntry> entries{{targets_[tidx].scale, &targets_[tidx]}};
    fold_entries_into_buffer(
        mistral_weight_name, entries, FoldDtype::F32, w_f32, out_dim, in_dim, num_threads);
    mark_applied(tidx);
    return true;
}

void SwiftLoRAStack::clear() {
    adapters.clear();
}

size_t SwiftLoRAStack::num_targets() const {
    size_t total = 0;
    for (const auto& ad : adapters) {
        total += ad.num_targets();
    }
    return total;
}

size_t SwiftLoRAStack::applied_count() const {
    size_t total = 0;
    for (const auto& ad : adapters) {
        total += ad.applied_count();
    }
    return total;
}

bool SwiftLoRAStack::has_target(const std::string& mistral_weight_name) const {
    for (const auto& ad : adapters) {
        if (ad.has_target(mistral_weight_name)) {
            return true;
        }
    }
    return false;
}

bool SwiftLoRAStack::load_all(
    const std::vector<SwiftLoRASpec>& specs,
    const NemoChonkConfig& cfg,
    std::string* err_out)
{
    clear();
    try {
        adapters.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            SwiftLoRAAdapter ad;
            ad.load(specs[i].dir, cfg, specs[i].scale);
            adapters.push_back(std::move(ad));
        }
        return true;
    } catch (const std::exception& e) {
        if (err_out != nullptr) {
            *err_out = e.what();
        }
        clear();
        return false;
    }
}

bool SwiftLoRAStack::fold_impl(
    const std::string& mistral_weight_name,
    int dtype_kind,
    void* dst_buf,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    std::vector<FoldEntry> entries;
    std::vector<std::pair<const SwiftLoRAAdapter*, size_t>> matched;
    for (const auto& ad : adapters) {
        auto it = ad.index_by_name_.find(mistral_weight_name);
        if (it != ad.index_by_name_.end()) {
            entries.push_back({ad.targets_[it->second].scale, &ad.targets_[it->second]});
            matched.emplace_back(&ad, it->second);
        }
    }
    if (entries.empty()) {
        return false;
    }
    fold_entries_into_buffer(
        mistral_weight_name, entries, static_cast<FoldDtype>(dtype_kind),
        dst_buf, out_dim, in_dim, num_threads);
    for (const auto& m : matched) {
        m.first->mark_applied(m.second);
    }
    return true;
}

bool SwiftLoRAStack::fold_into_bf16(
    const std::string& mistral_weight_name,
    uint16_t* w_bf16,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    return fold_impl(
        mistral_weight_name, static_cast<int>(FoldDtype::BF16), w_bf16, out_dim, in_dim, num_threads);
}

bool SwiftLoRAStack::fold_into_f16(
    const std::string& mistral_weight_name,
    uint16_t* w_f16,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    return fold_impl(
        mistral_weight_name, static_cast<int>(FoldDtype::F16), w_f16, out_dim, in_dim, num_threads);
}

bool SwiftLoRAStack::fold_into_f32(
    const std::string& mistral_weight_name,
    float* w_f32,
    int out_dim,
    int in_dim,
    int num_threads) const
{
    return fold_impl(
        mistral_weight_name, static_cast<int>(FoldDtype::F32), w_f32, out_dim, in_dim, num_threads);
}

bool SwiftLoRAStack::verify_all_applied(std::string* err_out) const {
    for (size_t i = 0; i < adapters.size(); ++i) {
        try {
            adapters[i].verify_all_applied();
        } catch (const std::exception& e) {
            if (err_out != nullptr) {
                *err_out = "adapter[" + std::to_string(i) + "]: " + e.what();
            }
            return false;
        }
    }
    return true;
}

} // namespace nemochonk
} // namespace hf
