#include "nemochonk_lora.hpp"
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
#include <cctype>
#include <cmath>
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

void assert_not_forbidden_key(const std::string& raw_key, const std::string& normalized_check) {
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
        ".wo_gate",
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
    } else if (entry.dtype == "BF16") {
        if (entry.nbytes != ne * sizeof(uint16_t)) {
            throw std::runtime_error("SwiftLoRA: BF16 byte size mismatch for '" + name + "'");
        }
        const auto* src = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < ne; ++i) {
            out[i] = bf16_bits_to_f32(src[i]);
        }
    } else if (entry.dtype == "F16") {
        if (entry.nbytes != ne * sizeof(uint16_t)) {
            throw std::runtime_error("SwiftLoRA: F16 byte size mismatch for '" + name + "'");
        }
        const auto* src = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < ne; ++i) {
            out[i] = fp16_bits_to_f32(src[i]);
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

} // namespace

std::string SwiftLoRAAdapter::canonicalize_target_key(
    const std::string& raw_base_key,
    const NemoChonkConfig& cfg,
    const std::unordered_map<std::string, std::string>* module_to_ckpt)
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
            assert_not_forbidden_key(raw_base_key, it->second);
            k = strip_prefix(it->second, "base_model.model.");
        }
    }

    assert_not_forbidden_key(raw_base_key, k);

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
            if (spec.is_gdp) {
                throw std::runtime_error(
                    "SwiftLoRA: forbidden LoRA target on GDP layer M (block " +
                    std::to_string(idx) + ", sublayer " + std::to_string(spec.mixer_sublayer_idx) +
                    "): '" + raw_base_key + "'");
            }
            const std::string proj = starts_with(rest, "mixer.")
                ? strip_prefix(rest, "mixer.")
                : strip_prefix(rest, "self_attn.");
            std::string ckpt_proj;
            if (proj == "wq" || proj == "wk" || proj == "wv" || proj == "wo") {
                ckpt_proj = proj;
            } else if (proj == "o_proj") {
                ckpt_proj = "wo";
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
        if (spec.is_gdp || sublayer_idx != spec.mixer_sublayer_idx) {
            throw std::runtime_error(
                "SwiftLoRA: forbidden LoRA target on GDP layer M (sublayer " +
                std::to_string(sublayer_idx) + "): '" + raw_base_key + "'");
        }
        const std::string proj = strip_prefix(rest, "attention.");
        if (proj == "wq" || proj == "wk" || proj == "wv" || proj == "wo") {
            return "layers." + std::to_string(sublayer_idx) + ".attention." + proj + ".weight";
        }
        if (proj == "o_proj") {
            return "layers." + std::to_string(sublayer_idx) + ".attention.wo.weight";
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

void SwiftLoRAAdapter::clear() {
    r = 0;
    alpha = 0.0f;
    use_rslora = true;
    user_scale = 1.0f;
    effective_scale = 0.0f;
    targets_.clear();
    index_by_name_.clear();
    applied_flags_.clear();
}

void SwiftLoRAAdapter::load(
    const std::string& adapter_dir,
    const NemoChonkConfig& cfg,
    float user_lora_scale)
{
    clear();

    if (!std::isfinite(user_lora_scale) || user_lora_scale < 0.0f) {
        throw std::runtime_error("SwiftLoRA: lora_scale must be finite and >= 0");
    }

    const fs::path ad_path(adapter_dir);
    fs::path cfg_path = ad_path / "swift_lora_config.json";
    if (!fs::is_regular_file(cfg_path)) {
        cfg_path = ad_path / "adapter_config.json";
    }
    if (!fs::is_regular_file(cfg_path)) {
        throw std::runtime_error(
            "SwiftLoRA: neither swift_lora_config.json nor adapter_config.json found in '" +
            adapter_dir + "'");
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
    r = acfg["r"].get<int>();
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

    use_rslora = acfg.value("use_rslora", true);
    user_scale = user_lora_scale;
    const double base_scale = use_rslora
        ? (static_cast<double>(alpha) / std::sqrt(static_cast<double>(r)))
        : (static_cast<double>(alpha) / static_cast<double>(r));
    effective_scale = static_cast<float>(base_scale * static_cast<double>(user_scale));

    std::unordered_map<std::string, std::string> module_to_ckpt;
    if (acfg.contains("module_to_ckpt") && acfg["module_to_ckpt"].is_object()) {
        for (auto it = acfg["module_to_ckpt"].begin(); it != acfg["module_to_ckpt"].end(); ++it) {
            if (it.value().is_string()) {
                module_to_ckpt.emplace(it.key(), it.value().get<std::string>());
            }
        }
    }

    const fs::path weights_path = ad_path / "adapter_model.safetensors";
    if (!fs::is_regular_file(weights_path)) {
        throw std::runtime_error(
            "SwiftLoRA: adapter_model.safetensors not found in '" + adapter_dir + "'");
    }

    CpuSafetensorsFile sf;
    sf.open(weights_path.string());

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
            assert_not_forbidden_key(full_k, full_k);
            throw std::runtime_error(
                "SwiftLoRA: unexpected tensor key without .lora_A/.lora_B suffix: '" + full_k + "'");
        }

        const std::string raw_base = full_k.substr(0, pos);
        const std::string canon = canonicalize_target_key(
            raw_base, cfg, module_to_ckpt.empty() ? nullptr : &module_to_ckpt);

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

        if (ra != r || rb != r) {
            throw std::runtime_error(
                "SwiftLoRA: rank mismatch for '" + canon + "': A has r=" + std::to_string(ra) +
                ", B has r=" + std::to_string(rb) + ", expected config r=" + std::to_string(r));
        }

        TargetPair tp;
        tp.mistral_weight_name = canon;
        tp.out_dim = out_dim;
        tp.in_dim = in_dim;
        tp.rank = r;
        tp.a = std::move(a_vec);
        tp.b = std::move(b_vec);

        const size_t idx = targets_.size();
        index_by_name_.emplace(tp.mistral_weight_name, idx);
        targets_.push_back(std::move(tp));
    }

    applied_flags_.assign(targets_.size(), 0);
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
    const TargetPair& tp = targets_[tidx];
    if (w_bf16 == nullptr) {
        throw std::runtime_error("SwiftLoRA: null w_bf16 pointer for '" + mistral_weight_name + "'");
    }
    if (tp.out_dim != out_dim || tp.in_dim != in_dim) {
        throw std::runtime_error(
            "SwiftLoRA: dimension mismatch for '" + mistral_weight_name + "': adapter has [" +
            std::to_string(tp.out_dim) + ", " + std::to_string(tp.in_dim) +
            "], base weight has [" + std::to_string(out_dim) + ", " + std::to_string(in_dim) + "]");
    }

    if (effective_scale != 0.0f) {
        const float sc = effective_scale;
        const int rank = tp.rank;
        const int eff_threads = resolve_thread_count(out_dim, in_dim, num_threads);
        parallel_rows(out_dim, eff_threads, [&](int o) {
            std::vector<float> acc(static_cast<size_t>(in_dim), 0.0f);
            const float* b_row = tp.b.data() + static_cast<size_t>(o) * static_cast<size_t>(rank);
            for (int k = 0; k < rank; ++k) {
                const float b_ok = b_row[k];
                const float* a_row = tp.a.data() + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
                for (int i = 0; i < in_dim; ++i) {
                    acc[static_cast<size_t>(i)] += b_ok * a_row[i];
                }
            }
            uint16_t* w_row = w_bf16 + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
            for (int i = 0; i < in_dim; ++i) {
                const float base = bf16_bits_to_f32(w_row[i]);
                w_row[i] = f32_to_bf16_bits(base + sc * acc[static_cast<size_t>(i)]);
            }
        });
    }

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
    const TargetPair& tp = targets_[tidx];
    if (w_f16 == nullptr) {
        throw std::runtime_error("SwiftLoRA: null w_f16 pointer for '" + mistral_weight_name + "'");
    }
    if (tp.out_dim != out_dim || tp.in_dim != in_dim) {
        throw std::runtime_error(
            "SwiftLoRA: dimension mismatch for '" + mistral_weight_name + "': adapter has [" +
            std::to_string(tp.out_dim) + ", " + std::to_string(tp.in_dim) +
            "], base weight has [" + std::to_string(out_dim) + ", " + std::to_string(in_dim) + "]");
    }

    if (effective_scale != 0.0f) {
        const float sc = effective_scale;
        const int rank = tp.rank;
        const int eff_threads = resolve_thread_count(out_dim, in_dim, num_threads);
        parallel_rows(out_dim, eff_threads, [&](int o) {
            std::vector<float> acc(static_cast<size_t>(in_dim), 0.0f);
            const float* b_row = tp.b.data() + static_cast<size_t>(o) * static_cast<size_t>(rank);
            for (int k = 0; k < rank; ++k) {
                const float b_ok = b_row[k];
                const float* a_row = tp.a.data() + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
                for (int i = 0; i < in_dim; ++i) {
                    acc[static_cast<size_t>(i)] += b_ok * a_row[i];
                }
            }
            uint16_t* w_row = w_f16 + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
            for (int i = 0; i < in_dim; ++i) {
                const float base = fp16_bits_to_f32(w_row[i]);
                w_row[i] = f32_to_fp16_bits(base + sc * acc[static_cast<size_t>(i)]);
            }
        });
    }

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
    const TargetPair& tp = targets_[tidx];
    if (w_f32 == nullptr) {
        throw std::runtime_error("SwiftLoRA: null w_f32 pointer for '" + mistral_weight_name + "'");
    }
    if (tp.out_dim != out_dim || tp.in_dim != in_dim) {
        throw std::runtime_error(
            "SwiftLoRA: dimension mismatch for '" + mistral_weight_name + "': adapter has [" +
            std::to_string(tp.out_dim) + ", " + std::to_string(tp.in_dim) +
            "], base weight has [" + std::to_string(out_dim) + ", " + std::to_string(in_dim) + "]");
    }

    if (effective_scale != 0.0f) {
        const float sc = effective_scale;
        const int rank = tp.rank;
        const int eff_threads = resolve_thread_count(out_dim, in_dim, num_threads);
        parallel_rows(out_dim, eff_threads, [&](int o) {
            std::vector<float> acc(static_cast<size_t>(in_dim), 0.0f);
            const float* b_row = tp.b.data() + static_cast<size_t>(o) * static_cast<size_t>(rank);
            for (int k = 0; k < rank; ++k) {
                const float b_ok = b_row[k];
                const float* a_row = tp.a.data() + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
                for (int i = 0; i < in_dim; ++i) {
                    acc[static_cast<size_t>(i)] += b_ok * a_row[i];
                }
            }
            float* w_row = w_f32 + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
            for (int i = 0; i < in_dim; ++i) {
                w_row[i] += sc * acc[static_cast<size_t>(i)];
            }
        });
    }

    mark_applied(tidx);
    return true;
}

} // namespace nemochonk
} // namespace hf
