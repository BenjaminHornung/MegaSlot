#include "nemochonk_decensor.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "arena_allocator.cuh"
#include "nemochonk_quant.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hf {
namespace nemochonk {

namespace {

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) {
        *err_out = msg;
    }
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

struct SafetensorsEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
};

bool parse_safetensors_entry(
    const nlohmann::json& hdr,
    const char* name,
    uint64_t payload_size,
    SafetensorsEntry& out,
    std::string* err_out)
{
    if (!hdr.contains(name) || !hdr[name].is_object()) {
        set_err(err_out, std::string("DecensorMap: missing tensor '") + name + "' in safetensors header");
        return false;
    }
    const auto& obj = hdr[name];
    if (!obj.contains("dtype") || !obj["dtype"].is_string()) {
        set_err(err_out, std::string("DecensorMap: missing/invalid dtype for tensor '") + name + "'");
        return false;
    }
    out.dtype = obj["dtype"].get<std::string>();

    if (!obj.contains("shape") || !obj["shape"].is_array()) {
        set_err(err_out, std::string("DecensorMap: missing/invalid shape for tensor '") + name + "'");
        return false;
    }
    out.shape.clear();
    for (const auto& dim_val : obj["shape"]) {
        if (!dim_val.is_number_integer()) {
            set_err(err_out, std::string("DecensorMap: non-integer shape dimension for tensor '") + name + "'");
            return false;
        }
        const int64_t d = dim_val.get<int64_t>();
        if (d < 0) {
            set_err(err_out, std::string("DecensorMap: negative shape dimension for tensor '") + name + "'");
            return false;
        }
        out.shape.push_back(d);
    }

    if (!obj.contains("data_offsets") || !obj["data_offsets"].is_array() || obj["data_offsets"].size() != 2) {
        set_err(err_out, std::string("DecensorMap: missing/invalid data_offsets for tensor '") + name + "'");
        return false;
    }
    const auto& offs = obj["data_offsets"];
    if (!offs[0].is_number_unsigned() && !(offs[0].is_number_integer() && offs[0].get<int64_t>() >= 0)) {
        set_err(err_out, std::string("DecensorMap: invalid start offset for tensor '") + name + "'");
        return false;
    }
    if (!offs[1].is_number_unsigned() && !(offs[1].is_number_integer() && offs[1].get<int64_t>() >= 0)) {
        set_err(err_out, std::string("DecensorMap: invalid end offset for tensor '") + name + "'");
        return false;
    }
    out.offset_begin = offs[0].get<uint64_t>();
    out.offset_end = offs[1].get<uint64_t>();
    if (out.offset_begin > out.offset_end || out.offset_end > payload_size) {
        set_err(err_out, std::string("DecensorMap: out-of-bounds data_offsets for tensor '") + name + "'");
        return false;
    }
    return true;
}

bool read_tensor_bytes(
    std::ifstream& is,
    uint64_t data_base,
    const SafetensorsEntry& entry,
    const char* name,
    uint64_t elem_size,
    uint64_t expected_elems,
    void* dst,
    std::string* err_out)
{
    uint64_t expected_bytes = 0;
    if (!checked_mul_u64(expected_elems, elem_size, expected_bytes)) {
        set_err(err_out, std::string("DecensorMap: byte size overflow for tensor '") + name + "'");
        return false;
    }
    const uint64_t actual_bytes = entry.offset_end - entry.offset_begin;
    if (actual_bytes != expected_bytes) {
        set_err(err_out,
                std::string("DecensorMap: byte size mismatch for tensor '") + name +
                    "' (got " + std::to_string(actual_bytes) +
                    ", expected " + std::to_string(expected_bytes) + ")");
        return false;
    }
    if (expected_bytes == 0) {
        return true;
    }
    const uint64_t file_off = data_base + entry.offset_begin;
    if (file_off > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        expected_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        set_err(err_out, std::string("DecensorMap: offset/size exceeds stream limits for tensor '") + name + "'");
        return false;
    }
    is.seekg(static_cast<std::streamoff>(file_off), std::ios::beg);
    is.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(expected_bytes));
    if (!is.good()) {
        set_err(err_out, std::string("DecensorMap: failed reading payload for tensor '") + name + "'");
        return false;
    }
    return true;
}

bool parse_json_nonneg_float(
    const nlohmann::json& j,
    const char* key,
    float& dst,
    std::string* err_out)
{
    if (!j.contains(key) || j[key].is_null()) {
        return true;
    }
    if (!j[key].is_number()) {
        set_err(err_out, std::string("DecensorMap: JSON field '") + key + "' must be a number");
        return false;
    }
    const double val = j[key].get<double>();
    if (!std::isfinite(val) || val < 0.0 || val > static_cast<double>(std::numeric_limits<float>::max())) {
        set_err(err_out, std::string("DecensorMap: JSON field '") + key + "' must be finite and >= 0");
        return false;
    }
    dst = static_cast<float>(val);
    return true;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ void decensor_dev_memcpy(void* dst, const void* src, size_t n) noexcept {
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(dst, src, n);
#elif defined(__CUDA_ARCH__)
    memcpy(dst, src, n);
#else
    std::memcpy(dst, src, n);
#endif
}

__device__ __forceinline__ float decensor_load_f32(float v) noexcept {
    return v;
}

__device__ __forceinline__ float decensor_load_f32(__nv_bfloat16 v) noexcept {
    static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t), "__nv_bfloat16 must be 16 bits");
    uint16_t bits = 0;
    decensor_dev_memcpy(&bits, &v, sizeof(uint16_t));
    return nemochonk_bf16_bits_to_f32(bits);
}

__device__ __forceinline__ void decensor_store_f32(float* dst, float v) noexcept {
    *dst = v;
}

__device__ __forceinline__ void decensor_store_f32(__nv_bfloat16* dst, float v) noexcept {
    const uint16_t bits = nemochonk_f32_to_bf16_bits(v);
    decensor_dev_memcpy(dst, &bits, sizeof(uint16_t));
}

template <typename T>
__global__ __launch_bounds__(256)
void nemochonk_decensor_project_kernel(
    T* __restrict__ x,
    const float* __restrict__ directions_k_dim,
    const float* __restrict__ thresholds_k,
    const float* __restrict__ layer_weight_ptr,
    int M,
    int dim,
    int K,
    float base_strength,
    float threshold_scale)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        return;
    }

    const float eff_strength = base_strength * (*layer_weight_ptr);
    if (eff_strength <= 0.0f) {
        return;
    }

    T* __restrict__ row = x + static_cast<size_t>(m) * static_cast<size_t>(dim);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float partial[DecensorMap::MAX_RANK];
#pragma unroll
    for (int j = 0; j < DecensorMap::MAX_RANK; ++j) {
        partial[j] = 0.0f;
    }

    for (int i = tid; i < dim; i += 256) {
        const float xv = decensor_load_f32(row[i]);
        for (int j = 0; j < K; ++j) {
            partial[j] += xv * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
        }
    }

    __shared__ float s_warp[8][DecensorMap::MAX_RANK];
    for (int j = 0; j < K; ++j) {
        float v = partial[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            s_warp[warp][j] = v;
        }
    }
    __syncthreads();

    __shared__ float s_coeff[DecensorMap::MAX_RANK];
    __shared__ int s_any_active;
    if (tid == 0) {
        int any_active = 0;
        for (int j = 0; j < K; ++j) {
            float p = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                p += s_warp[w][j];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
            s_coeff[j] = c;
            if (c > 0.0f) {
                any_active = 1;
            }
        }
        s_any_active = any_active;
    }
    __syncthreads();

    if (!s_any_active) {
        return;
    }

    for (int i = tid; i < dim; i += 256) {
        float delta = 0.0f;
        for (int j = 0; j < K; ++j) {
            const float c = s_coeff[j];
            if (c > 0.0f) {
                delta += c * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
            }
        }
        if (delta != 0.0f) {
            const float xv = decensor_load_f32(row[i]);
            decensor_store_f32(&row[i], xv - delta);
        }
    }
}

__global__ void nemochonk_decensor_wide_res_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ directions_k_dim,
    const float* __restrict__ thresholds_k,
    const float* __restrict__ layer_weight_ptr,
    const float* __restrict__ mode_strength_ptr,
    int M,
    int num_residuals,
    int dim,
    int K,
    float threshold_scale,
    int mode_stride = 0)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || num_residuals <= 0) {
        return;
    }

    const float eff_strength = mode_strength_ptr[mode_stride ? m : 0] * (*layer_weight_ptr);
    if (eff_strength <= 0.0f) {
        return;
    }

    float* __restrict__ tok_streams =
        streams + static_cast<size_t>(m) * static_cast<size_t>(num_residuals) * static_cast<size_t>(dim);
    const float inv_r = 1.0f / static_cast<float>(num_residuals);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float partial[DecensorMap::MAX_RANK];
#pragma unroll
    for (int j = 0; j < DecensorMap::MAX_RANK; ++j) {
        partial[j] = 0.0f;
    }

    for (int i = tid; i < dim; i += 256) {
        float h = 0.0f;
        for (int r = 0; r < num_residuals; ++r) {
            h += tok_streams[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
        }
        h *= inv_r;
        for (int j = 0; j < K; ++j) {
            partial[j] += h * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
        }
    }

    __shared__ float s_warp[8][DecensorMap::MAX_RANK];
    for (int j = 0; j < K; ++j) {
        float v = partial[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            s_warp[warp][j] = v;
        }
    }
    __syncthreads();

    __shared__ float s_coeff[DecensorMap::MAX_RANK];
    __shared__ int s_any_active;
    if (tid == 0) {
        int any_active = 0;
        for (int j = 0; j < K; ++j) {
            float p = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                p += s_warp[w][j];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
            s_coeff[j] = c;
            if (c > 0.0f) {
                any_active = 1;
            }
        }
        s_any_active = any_active;
    }
    __syncthreads();

    if (!s_any_active) {
        return;
    }

    for (int i = tid; i < dim; i += 256) {
        float delta = 0.0f;
        for (int j = 0; j < K; ++j) {
            const float c = s_coeff[j];
            if (c > 0.0f) {
                delta += c * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
            }
        }
        if (delta != 0.0f) {
            for (int r = 0; r < num_residuals; ++r) {
                tok_streams[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i)] -= delta;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sprint-2D: wide-residual decensor over the FP24 (E8M15) split planes.
//
// When NEFON_WIDE_RES_FP24=1 the wide residual streams are kept as two planes
// (`hi`: bits 31..16, `lo`: bits 15..8) instead of one FP32 buffer, which is
// why decensor and wide_res_fp24 used to be mutually exclusive
// (nemochonk_engine.cu:7390-7396). These kernels remove that exclusion.
//
// Vectorised fast path: 4 FP24 elements are moved with one global_load_dwordx2
// (hi) plus one global_load_dword (lo). Pass 1 keeps every decoded (tile,
// residual) quad in registers while it accumulates the rank-K projection, so
// pass 2 needs no second read -- each FP24 element is read from VRAM exactly
// once, matching the FP32 kernel's two-pass traffic at 3/4 of the bytes.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void decensor_fp24_load4(
    const uint16_t* __restrict__ hi,
    const uint8_t* __restrict__ lo,
    float* out4) noexcept
{
    const uint2 hp = *reinterpret_cast<const uint2*>(hi);
    const uint32_t lp = *reinterpret_cast<const uint32_t*>(lo);
    out4[0] = decensor_fp24_to_fp32(static_cast<uint16_t>(hp.x & 0xFFFFu),
                                    static_cast<uint8_t>(lp & 0xFFu));
    out4[1] = decensor_fp24_to_fp32(static_cast<uint16_t>(hp.x >> 16),
                                    static_cast<uint8_t>((lp >> 8) & 0xFFu));
    out4[2] = decensor_fp24_to_fp32(static_cast<uint16_t>(hp.y & 0xFFFFu),
                                    static_cast<uint8_t>((lp >> 16) & 0xFFu));
    out4[3] = decensor_fp24_to_fp32(static_cast<uint16_t>(hp.y >> 16),
                                    static_cast<uint8_t>((lp >> 24) & 0xFFu));
}

__device__ __forceinline__ void decensor_fp24_store4(
    uint16_t* __restrict__ hi,
    uint8_t* __restrict__ lo,
    const float* in4) noexcept
{
    uint16_t h[4];
    uint8_t l[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        decensor_fp32_to_fp24_rne(in4[c], h[c], l[c]);
    }
    uint2 hp;
    hp.x = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
    hp.y = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
    *reinterpret_cast<uint2*>(hi) = hp;
    *reinterpret_cast<uint32_t*>(lo) =
        static_cast<uint32_t>(l[0]) | (static_cast<uint32_t>(l[1]) << 8) |
        (static_cast<uint32_t>(l[2]) << 16) | (static_cast<uint32_t>(l[3]) << 24);
}

// Register-buffered fast path. `dim == TILES * 1024` and
// `num_residuals == RES` are guaranteed by the launcher, so both are compile
// time constants here.
template <int TILES, int RES>
__global__ __launch_bounds__(256)
void nemochonk_decensor_wide_res_fp24_buf_kernel(
    uint16_t* __restrict__ stream_hi,
    uint8_t* __restrict__ stream_lo,
    const float* __restrict__ directions_k_dim,
    const float* __restrict__ thresholds_k,
    const float* __restrict__ layer_weight_ptr,
    const float* __restrict__ mode_strength_ptr,
    int M,
    int K,
    float threshold_scale,
    int mode_stride = 0)
{
    static_assert(TILES >= 1 && TILES <= 4, "TILES out of supported range");
    static_assert(RES >= 1 && RES <= 4, "RES out of supported range");
    constexpr int kDim4 = TILES * 256; // float4 lanes per residual stream
    constexpr int kDim = kDim4 * 4;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        return;
    }

    const float eff_strength = mode_strength_ptr[mode_stride ? m : 0] * (*layer_weight_ptr);
    if (eff_strength <= 0.0f) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t tok_off =
        static_cast<size_t>(m) * static_cast<size_t>(RES) * static_cast<size_t>(kDim);
    uint16_t* __restrict__ tok_hi = stream_hi + tok_off;
    uint8_t* __restrict__ tok_lo = stream_lo + tok_off;

    constexpr float kInvR = 1.0f / static_cast<float>(RES);

    float buf[TILES][RES][4];
    float partial[DecensorMap::MAX_RANK];
#pragma unroll
    for (int j = 0; j < DecensorMap::MAX_RANK; ++j) {
        partial[j] = 0.0f;
    }

#pragma unroll
    for (int t = 0; t < TILES; ++t) {
        const size_t e = static_cast<size_t>(t * 256 + tid) * 4u;
        float h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RES; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(kDim) + e;
            decensor_fp24_load4(tok_hi + off, tok_lo + off, buf[t][r]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                h[c] += buf[t][r][c];
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            h[c] *= kInvR;
        }
        for (int j = 0; j < K; ++j) {
            const float4 d4 = *reinterpret_cast<const float4*>(
                directions_k_dim + static_cast<size_t>(j) * static_cast<size_t>(kDim) + e);
            partial[j] += h[0] * d4.x + h[1] * d4.y + h[2] * d4.z + h[3] * d4.w;
        }
    }

    __shared__ float s_warp[8][DecensorMap::MAX_RANK];
    for (int j = 0; j < K; ++j) {
        float v = partial[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            s_warp[warp][j] = v;
        }
    }
    __syncthreads();

    __shared__ float s_coeff[DecensorMap::MAX_RANK];
    __shared__ int s_any_active;
    if (tid == 0) {
        int any_active = 0;
        for (int j = 0; j < K; ++j) {
            float p = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                p += s_warp[w][j];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
            s_coeff[j] = c;
            if (c > 0.0f) {
                any_active = 1;
            }
        }
        s_any_active = any_active;
    }
    __syncthreads();

    if (!s_any_active) {
        return;
    }

#pragma unroll
    for (int t = 0; t < TILES; ++t) {
        const size_t e = static_cast<size_t>(t * 256 + tid) * 4u;
        float delta[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < K; ++j) {
            const float c = s_coeff[j];
            if (c > 0.0f) {
                const float4 d4 = *reinterpret_cast<const float4*>(
                    directions_k_dim + static_cast<size_t>(j) * static_cast<size_t>(kDim) + e);
                delta[0] += c * d4.x;
                delta[1] += c * d4.y;
                delta[2] += c * d4.z;
                delta[3] += c * d4.w;
            }
        }
        // Re-encoding an FP24-representable value is exactly idempotent, so a
        // quad with a single non-zero component may be stored whole without
        // disturbing the zero-delta lanes.
        if (delta[0] == 0.0f && delta[1] == 0.0f && delta[2] == 0.0f && delta[3] == 0.0f) {
            continue;
        }
#pragma unroll
        for (int r = 0; r < RES; ++r) {
            float out[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                out[c] = buf[t][r][c] - delta[c];
            }
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(kDim) + e;
            decensor_fp24_store4(tok_hi + off, tok_lo + off, out);
        }
    }
}

// Scalar two-pass fallback for any `dim` / `num_residuals` / alignment the
// vectorised path cannot take. Mirrors nemochonk_decensor_wide_res_f32_kernel
// element for element.
__global__ __launch_bounds__(256)
void nemochonk_decensor_wide_res_fp24_generic_kernel(
    uint16_t* __restrict__ stream_hi,
    uint8_t* __restrict__ stream_lo,
    const float* __restrict__ directions_k_dim,
    const float* __restrict__ thresholds_k,
    const float* __restrict__ layer_weight_ptr,
    const float* __restrict__ mode_strength_ptr,
    int M,
    int num_residuals,
    int dim,
    int K,
    float threshold_scale,
    int mode_stride = 0)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || num_residuals <= 0) {
        return;
    }

    const float eff_strength = mode_strength_ptr[mode_stride ? m : 0] * (*layer_weight_ptr);
    if (eff_strength <= 0.0f) {
        return;
    }

    const size_t tok_off =
        static_cast<size_t>(m) * static_cast<size_t>(num_residuals) * static_cast<size_t>(dim);
    uint16_t* __restrict__ tok_hi = stream_hi + tok_off;
    uint8_t* __restrict__ tok_lo = stream_lo + tok_off;
    const float inv_r = 1.0f / static_cast<float>(num_residuals);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float partial[DecensorMap::MAX_RANK];
#pragma unroll
    for (int j = 0; j < DecensorMap::MAX_RANK; ++j) {
        partial[j] = 0.0f;
    }

    for (int i = tid; i < dim; i += 256) {
        float h = 0.0f;
        for (int r = 0; r < num_residuals; ++r) {
            const size_t o = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i);
            h += decensor_fp24_to_fp32(tok_hi[o], tok_lo[o]);
        }
        h *= inv_r;
        for (int j = 0; j < K; ++j) {
            partial[j] += h * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
        }
    }

    __shared__ float s_warp[8][DecensorMap::MAX_RANK];
    for (int j = 0; j < K; ++j) {
        float v = partial[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            s_warp[warp][j] = v;
        }
    }
    __syncthreads();

    __shared__ float s_coeff[DecensorMap::MAX_RANK];
    __shared__ int s_any_active;
    if (tid == 0) {
        int any_active = 0;
        for (int j = 0; j < K; ++j) {
            float p = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                p += s_warp[w][j];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
            s_coeff[j] = c;
            if (c > 0.0f) {
                any_active = 1;
            }
        }
        s_any_active = any_active;
    }
    __syncthreads();

    if (!s_any_active) {
        return;
    }

    for (int i = tid; i < dim; i += 256) {
        float delta = 0.0f;
        for (int j = 0; j < K; ++j) {
            const float c = s_coeff[j];
            if (c > 0.0f) {
                delta += c * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
            }
        }
        if (delta != 0.0f) {
            for (int r = 0; r < num_residuals; ++r) {
                const size_t o = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i);
                const float v = decensor_fp24_to_fp32(tok_hi[o], tok_lo[o]) - delta;
                decensor_fp32_to_fp24_rne(v, tok_hi[o], tok_lo[o]);
            }
        }
    }
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace

bool DecensorMap::load_from_path(const std::string& path, std::string* err_out) {
    *this = DecensorMap{};
    if (path.empty()) {
        set_err(err_out, "DecensorMap: empty path");
        return false;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path in_path(path);
    if (!fs::exists(in_path, ec) || ec) {
        set_err(err_out, "DecensorMap: path does not exist: " + path);
        return false;
    }

    fs::path st_path;
    fs::path json_path;
    if (fs::is_directory(in_path, ec) && !ec) {
        st_path = in_path / "nemochonk_decensor_map.safetensors";
        const fs::path candidate_json = in_path / "nemochonk_decensor_map.json";
        if (fs::exists(candidate_json, ec) && !ec && fs::is_regular_file(candidate_json, ec) && !ec) {
            json_path = candidate_json;
        }
    } else if (fs::is_regular_file(in_path, ec) && !ec) {
        st_path = in_path;
        const fs::path parent = in_path.parent_path();
        const fs::path stem_json = parent / (in_path.stem().string() + ".json");
        const fs::path default_json = parent / "nemochonk_decensor_map.json";
        if (fs::exists(stem_json, ec) && !ec && fs::is_regular_file(stem_json, ec) && !ec) {
            json_path = stem_json;
        } else if (fs::exists(default_json, ec) && !ec && fs::is_regular_file(default_json, ec) && !ec) {
            json_path = default_json;
        }
    } else {
        set_err(err_out, "DecensorMap: path is neither a directory nor a regular file: " + path);
        return false;
    }

    if (!fs::exists(st_path, ec) || ec || !fs::is_regular_file(st_path, ec) || ec) {
        set_err(err_out, "DecensorMap: missing safetensors file: " + st_path.string());
        return false;
    }

    std::ifstream is(st_path, std::ios::binary | std::ios::ate);
    if (!is.is_open()) {
        set_err(err_out, "DecensorMap: failed to open safetensors file: " + st_path.string());
        return false;
    }
    const std::streamoff end_pos = is.tellg();
    if (end_pos < 8) {
        set_err(err_out, "DecensorMap: invalid/truncated safetensors file (< 8 bytes): " + st_path.string());
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    is.seekg(0, std::ios::beg);

    uint64_t hdr_len = 0;
    is.read(reinterpret_cast<char*>(&hdr_len), sizeof(uint64_t));
    if (!is.good()) {
        set_err(err_out, "DecensorMap: failed to read safetensors header length");
        return false;
    }
    constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
    if (hdr_len < 2 || hdr_len > kMaxHeaderBytes || hdr_len > file_size - 8) {
        set_err(err_out, "DecensorMap: corrupt safetensors header length");
        return false;
    }

    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    is.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!is.good()) {
        set_err(err_out, "DecensorMap: failed to read safetensors header JSON");
        return false;
    }

    const nlohmann::json hdr = nlohmann::json::parse(hdr_str, nullptr, false);
    if (hdr.is_discarded() || !hdr.is_object()) {
        set_err(err_out, "DecensorMap: malformed safetensors JSON header");
        return false;
    }

    const uint64_t data_base = 8ULL + hdr_len;
    const uint64_t payload_size = file_size - data_base;

    SafetensorsEntry e_indices;
    SafetensorsEntry e_dirs;
    SafetensorsEntry e_taus;
    SafetensorsEntry e_weights;
    if (!parse_safetensors_entry(hdr, "layer_indices", payload_size, e_indices, err_out) ||
        !parse_safetensors_entry(hdr, "directions", payload_size, e_dirs, err_out) ||
        !parse_safetensors_entry(hdr, "thresholds", payload_size, e_taus, err_out) ||
        !parse_safetensors_entry(hdr, "layer_weights", payload_size, e_weights, err_out)) {
        return false;
    }

    if (e_indices.dtype != "I32") {
        set_err(err_out, "DecensorMap: 'layer_indices' dtype must be I32, got " + e_indices.dtype);
        return false;
    }
    if (e_dirs.dtype != "F32") {
        set_err(err_out, "DecensorMap: 'directions' dtype must be F32, got " + e_dirs.dtype);
        return false;
    }
    if (e_taus.dtype != "F32") {
        set_err(err_out, "DecensorMap: 'thresholds' dtype must be F32, got " + e_taus.dtype);
        return false;
    }
    if (e_weights.dtype != "F32") {
        set_err(err_out, "DecensorMap: 'layer_weights' dtype must be F32, got " + e_weights.dtype);
        return false;
    }

    if (e_indices.shape.size() != 1) {
        set_err(err_out, "DecensorMap: 'layer_indices' must be 1D [N_hot]");
        return false;
    }
    if (e_dirs.shape.size() != 3) {
        set_err(err_out, "DecensorMap: 'directions' must be 3D [N_hot, K, dim]");
        return false;
    }
    if (e_taus.shape.size() != 2) {
        set_err(err_out, "DecensorMap: 'thresholds' must be 2D [N_hot, K]");
        return false;
    }
    if (e_weights.shape.size() != 1) {
        set_err(err_out, "DecensorMap: 'layer_weights' must be 1D [N_hot]");
        return false;
    }

    const int64_t n_hot64 = e_indices.shape[0];
    const int64_t k64 = e_dirs.shape[1];
    const int64_t dim64 = e_dirs.shape[2];
    if (n_hot64 <= 0 || k64 <= 0 || dim64 <= 0) {
        set_err(err_out, "DecensorMap: N_hot, K, and dim must all be > 0");
        return false;
    }
    if (k64 > MAX_RANK) {
        set_err(err_out, "DecensorMap: rank K=" + std::to_string(k64) + " exceeds MAX_RANK=" + std::to_string(MAX_RANK));
        return false;
    }
    if (n_hot64 > std::numeric_limits<int>::max() ||
        k64 > std::numeric_limits<int>::max() ||
        dim64 > std::numeric_limits<int>::max()) {
        set_err(err_out, "DecensorMap: dimension exceeds int32 range");
        return false;
    }
    if (e_dirs.shape[0] != n_hot64 ||
        e_taus.shape[0] != n_hot64 || e_taus.shape[1] != k64 ||
        e_weights.shape[0] != n_hot64) {
        set_err(err_out, "DecensorMap: shape mismatch across decensor tensors");
        return false;
    }

    uint64_t n_hot_k = 0;
    uint64_t dirs_elems = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(n_hot64), static_cast<uint64_t>(k64), n_hot_k) ||
        !checked_mul_u64(n_hot_k, static_cast<uint64_t>(dim64), dirs_elems)) {
        set_err(err_out, "DecensorMap: tensor element count overflow");
        return false;
    }

    DecensorMap loaded;
    loaded.num_hotspots = static_cast<int>(n_hot64);
    loaded.rank = static_cast<int>(k64);
    loaded.dim = static_cast<int>(dim64);

    loaded.layer_indices.resize(static_cast<size_t>(n_hot64));
    loaded.directions.resize(static_cast<size_t>(dirs_elems));
    loaded.thresholds.resize(static_cast<size_t>(n_hot_k));
    loaded.layer_weights.resize(static_cast<size_t>(n_hot64));

    if (!read_tensor_bytes(is, data_base, e_indices, "layer_indices", sizeof(int32_t),
                           static_cast<uint64_t>(n_hot64), loaded.layer_indices.data(), err_out) ||
        !read_tensor_bytes(is, data_base, e_dirs, "directions", sizeof(float),
                           dirs_elems, loaded.directions.data(), err_out) ||
        !read_tensor_bytes(is, data_base, e_taus, "thresholds", sizeof(float),
                           n_hot_k, loaded.thresholds.data(), err_out) ||
        !read_tensor_bytes(is, data_base, e_weights, "layer_weights", sizeof(float),
                           static_cast<uint64_t>(n_hot64), loaded.layer_weights.data(), err_out)) {
        return false;
    }

    int json_num_blocks = -1;
    if (!json_path.empty()) {
        std::ifstream jis(json_path);
        if (!jis.is_open()) {
            set_err(err_out, "DecensorMap: failed to open companion JSON: " + json_path.string());
            return false;
        }
        const nlohmann::json j = nlohmann::json::parse(jis, nullptr, false);
        if (j.is_discarded() || !j.is_object()) {
            set_err(err_out, "DecensorMap: malformed companion JSON: " + json_path.string());
            return false;
        }
        if (!j.contains("format") || !j["format"].is_string() ||
            j["format"].get<std::string>() != "nemochonk_decensor_v1") {
            set_err(err_out, "DecensorMap: JSON 'format' must be 'nemochonk_decensor_v1'");
            return false;
        }
        if (!parse_json_nonneg_float(j, "default_think_strength", loaded.default_think_strength, err_out) ||
            !parse_json_nonneg_float(j, "default_answer_strength", loaded.default_answer_strength, err_out) ||
            !parse_json_nonneg_float(j, "default_threshold_scale", loaded.default_threshold_scale, err_out)) {
            return false;
        }
        if (j.contains("num_blocks") && !j["num_blocks"].is_null()) {
            if (!j["num_blocks"].is_number_integer()) {
                set_err(err_out, "DecensorMap: JSON 'num_blocks' must be an integer");
                return false;
            }
            const int64_t nb = j["num_blocks"].get<int64_t>();
            if (nb <= 0 || nb > std::numeric_limits<int>::max()) {
                set_err(err_out, "DecensorMap: JSON 'num_blocks' out of range");
                return false;
            }
            json_num_blocks = static_cast<int>(nb);
        }
        if (j.contains("dim") && !j["dim"].is_null()) {
            if (!j["dim"].is_number_integer() || j["dim"].get<int64_t>() != dim64) {
                set_err(err_out, "DecensorMap: JSON 'dim' does not match safetensors shape");
                return false;
            }
        }
        if (j.contains("rank") && !j["rank"].is_null()) {
            if (!j["rank"].is_number_integer() || j["rank"].get<int64_t>() != k64) {
                set_err(err_out, "DecensorMap: JSON 'rank' does not match safetensors shape");
                return false;
            }
        }
        if (j.contains("num_hotspots") && !j["num_hotspots"].is_null()) {
            if (!j["num_hotspots"].is_number_integer() || j["num_hotspots"].get<int64_t>() != n_hot64) {
                set_err(err_out, "DecensorMap: JSON 'num_hotspots' does not match safetensors shape");
                return false;
            }
        }
    }

    for (size_t i = 0; i < loaded.layer_indices.size(); ++i) {
        const int32_t idx = loaded.layer_indices[i];
        if (idx < 0) {
            set_err(err_out, "DecensorMap: negative layer index in layer_indices");
            return false;
        }
        if (i > 0 && idx <= loaded.layer_indices[i - 1]) {
            set_err(err_out, "DecensorMap: layer_indices must be strictly increasing and unique");
            return false;
        }
    }

    const int32_t max_layer_idx = loaded.layer_indices.back();
    if (json_num_blocks > 0) {
        if (max_layer_idx >= json_num_blocks) {
            set_err(err_out, "DecensorMap: layer_indices contains index >= JSON num_blocks");
            return false;
        }
        loaded.num_blocks = json_num_blocks;
    } else {
        if (max_layer_idx == std::numeric_limits<int32_t>::max()) {
            set_err(err_out, "DecensorMap: layer index overflow");
            return false;
        }
        loaded.num_blocks = static_cast<int>(max_layer_idx) + 1;
    }

    for (float v : loaded.directions) {
        if (!std::isfinite(v)) {
            set_err(err_out, "DecensorMap: non-finite value in directions");
            return false;
        }
    }
    for (float v : loaded.thresholds) {
        if (!std::isfinite(v)) {
            set_err(err_out, "DecensorMap: non-finite value in thresholds");
            return false;
        }
    }
    for (float v : loaded.layer_weights) {
        if (!std::isfinite(v) || v < 0.0f) {
            set_err(err_out, "DecensorMap: layer_weights must be finite and >= 0");
            return false;
        }
    }

    loaded.block_to_slot.assign(static_cast<size_t>(loaded.num_blocks), -1);
    for (int slot = 0; slot < loaded.num_hotspots; ++slot) {
        loaded.block_to_slot[static_cast<size_t>(loaded.layer_indices[static_cast<size_t>(slot)])] = slot;
    }

    *this = std::move(loaded);
    return true;
}

void apply_decensor_cpu_f32(
    float* x,
    int M,
    int dim,
    const float* directions_k_dim,
    const float* thresholds_k,
    int K,
    float eff_strength,
    float threshold_scale)
{
    if (x == nullptr || directions_k_dim == nullptr || thresholds_k == nullptr ||
        M <= 0 || dim <= 0 || K <= 0 || eff_strength <= 0.0f) {
        return;
    }

    float stack_coeff[DecensorMap::MAX_RANK];
    std::vector<float> heap_coeff;
    float* coeff = stack_coeff;
    if (K > DecensorMap::MAX_RANK) {
        heap_coeff.resize(static_cast<size_t>(K));
        coeff = heap_coeff.data();
    }

    for (int m = 0; m < M; ++m) {
        float* row = x + static_cast<size_t>(m) * static_cast<size_t>(dim);
        bool any_active = false;

        for (int j = 0; j < K; ++j) {
            const float* d_row = directions_k_dim + static_cast<size_t>(j) * static_cast<size_t>(dim);
            float p = 0.0f;
            for (int i = 0; i < dim; ++i) {
                p += row[i] * d_row[i];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            if (excess > 0.0f) {
                const float c = eff_strength * excess;
                coeff[j] = c;
                if (c > 0.0f) {
                    any_active = true;
                }
            } else {
                coeff[j] = 0.0f;
            }
        }

        if (!any_active) {
            continue;
        }

        for (int i = 0; i < dim; ++i) {
            float delta = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float c = coeff[j];
                if (c > 0.0f) {
                    delta += c * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
                }
            }
            row[i] -= delta;
        }
    }
}

void apply_decensor_block_cpu_f32(
    float* x,
    int M,
    int block_idx,
    bool in_think_mode,
    const DecensorMap& map,
    const DecensorConfig& cfg)
{
    if (!map.is_loaded() || x == nullptr || M <= 0 || cfg.strength_scale <= 0.0f) {
        return;
    }
    const int slot = map.slot_for_block(block_idx);
    if (slot < 0) {
        return;
    }
    const float eff_strength = map.resolve_eff_strength(slot, in_think_mode, cfg);
    if (eff_strength <= 0.0f) {
        return;
    }
    const float eff_tau_scale = map.resolve_threshold_scale(cfg);
    const size_t dir_off = static_cast<size_t>(slot) * static_cast<size_t>(map.rank) * static_cast<size_t>(map.dim);
    const size_t tau_off = static_cast<size_t>(slot) * static_cast<size_t>(map.rank);
    apply_decensor_cpu_f32(
        x,
        M,
        map.dim,
        map.directions.data() + dir_off,
        map.thresholds.data() + tau_off,
        map.rank,
        eff_strength,
        eff_tau_scale);
}

void apply_decensor_wide_res_cpu_f32(
    float* streams,
    int M,
    int num_residuals,
    int dim,
    const float* directions_k_dim,
    const float* thresholds_k,
    int K,
    float eff_strength,
    float threshold_scale)
{
    if (streams == nullptr || directions_k_dim == nullptr || thresholds_k == nullptr) {
        return;
    }
    if (M <= 0 || num_residuals <= 0 || dim <= 0 || K <= 0 || K > DecensorMap::MAX_RANK || eff_strength <= 0.0f) {
        return;
    }

    const float inv_r = 1.0f / static_cast<float>(num_residuals);
    float coeff[DecensorMap::MAX_RANK];
    for (int m = 0; m < M; ++m) {
        float* tok = streams + static_cast<size_t>(m) * static_cast<size_t>(num_residuals) * static_cast<size_t>(dim);
        bool any_active = false;
        for (int j = 0; j < K; ++j) {
            const float* d = directions_k_dim + static_cast<size_t>(j) * static_cast<size_t>(dim);
            float p = 0.0f;
            for (int i = 0; i < dim; ++i) {
                float h = 0.0f;
                for (int r = 0; r < num_residuals; ++r) {
                    h += tok[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
                }
                p += (h * inv_r) * d[i];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            if (excess > 0.0f) {
                const float c = eff_strength * excess;
                coeff[j] = c;
                if (c > 0.0f) any_active = true;
            } else {
                coeff[j] = 0.0f;
            }
        }
        if (!any_active) {
            continue;
        }
        for (int i = 0; i < dim; ++i) {
            float delta = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float c = coeff[j];
                if (c > 0.0f) {
                    delta += c * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
                }
            }
            if (delta != 0.0f) {
                for (int r = 0; r < num_residuals; ++r) {
                    tok[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i)] -= delta;
                }
            }
        }
    }
}

void apply_decensor_wide_res_fp24_cpu(
    uint16_t* stream_hi,
    uint8_t* stream_lo,
    int M,
    int num_residuals,
    int dim,
    const float* directions_k_dim,
    const float* thresholds_k,
    int K,
    float eff_strength,
    float threshold_scale,
    int read_limit_m)
{
    if (stream_hi == nullptr || stream_lo == nullptr ||
        directions_k_dim == nullptr || thresholds_k == nullptr) {
        return;
    }
    if (M <= 0 || num_residuals <= 0 || dim <= 0 || K <= 0 || K > DecensorMap::MAX_RANK || eff_strength <= 0.0f) {
        return;
    }
    const int eff_m = (read_limit_m >= 0) ? ((read_limit_m < M) ? read_limit_m : M) : M;
    if (eff_m <= 0) {
        return;
    }

    const float inv_r = 1.0f / static_cast<float>(num_residuals);
    float coeff[DecensorMap::MAX_RANK];
    for (int m = 0; m < eff_m; ++m) {
        const size_t tok = static_cast<size_t>(m) * static_cast<size_t>(num_residuals) * static_cast<size_t>(dim);
        uint16_t* th = stream_hi + tok;
        uint8_t* tl = stream_lo + tok;
        bool any_active = false;
        for (int j = 0; j < K; ++j) {
            const float* d = directions_k_dim + static_cast<size_t>(j) * static_cast<size_t>(dim);
            float p = 0.0f;
            for (int i = 0; i < dim; ++i) {
                float h = 0.0f;
                for (int r = 0; r < num_residuals; ++r) {
                    const size_t o = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i);
                    h += decensor_fp24_to_fp32(th[o], tl[o]);
                }
                p += (h * inv_r) * d[i];
            }
            const float excess = p - thresholds_k[j] * threshold_scale;
            if (excess > 0.0f) {
                const float c = eff_strength * excess;
                coeff[j] = c;
                if (c > 0.0f) any_active = true;
            } else {
                coeff[j] = 0.0f;
            }
        }
        if (!any_active) {
            continue;
        }
        for (int i = 0; i < dim; ++i) {
            float delta = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float c = coeff[j];
                if (c > 0.0f) {
                    delta += c * directions_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
                }
            }
            if (delta != 0.0f) {
                for (int r = 0; r < num_residuals; ++r) {
                    const size_t o = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i);
                    const float v = decensor_fp24_to_fp32(th[o], tl[o]) - delta;
                    decensor_fp32_to_fp24_rne(v, th[o], tl[o]);
                }
            }
        }
    }
}

bool DecensorGpuState::prepare_launch(
    int M,
    int block_idx,
    bool in_think_mode,
    const DecensorConfig& cfg,
    int& out_slot,
    float& out_base_strength,
    float& out_threshold_scale) const noexcept
{
    if (!uploaded_ || M <= 0 || cfg.strength_scale <= 0.0f) {
        return false;
    }
    if (block_idx < 0 || block_idx >= num_blocks_) {
        return false;
    }
    const int slot = block_to_slot_[static_cast<size_t>(block_idx)];
    if (slot < 0 || slot >= num_hotspots_) {
        return false;
    }
    const float mode_strength = in_think_mode
        ? (cfg.think_strength >= 0.0f ? cfg.think_strength : default_think_strength_)
        : (cfg.answer_strength >= 0.0f ? cfg.answer_strength : default_answer_strength_);
    if (mode_strength <= 0.0f) {
        return false;
    }
    const float base_strength = cfg.strength_scale * mode_strength;
    const float eff_strength = base_strength * layer_weights_[static_cast<size_t>(slot)];
    if (eff_strength <= 0.0f) {
        return false;
    }
    out_slot = slot;
    out_base_strength = base_strength;
    out_threshold_scale = (cfg.threshold_scale >= 0.0f) ? cfg.threshold_scale : default_threshold_scale_;
    return true;
}

DecensorBlockDeviceView DecensorGpuState::block_device_view(
    int block_idx, const DecensorConfig& cfg) const noexcept
{
    DecensorBlockDeviceView v{};
    if (!uploaded_ || d_directions_ == nullptr || d_thresholds_ == nullptr ||
        d_layer_weights_ == nullptr || d_mode_strength_ == nullptr ||
        block_idx < 0 || block_idx >= num_blocks_) {
        return v;
    }
    const int slot = block_to_slot_[static_cast<size_t>(block_idx)];
    if (slot < 0 || slot >= num_hotspots_) {
        return v;
    }
    const size_t dir_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_) * static_cast<size_t>(dim_);
    const size_t tau_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_);
    v.directions = d_directions_ + dir_off;
    v.thresholds = d_thresholds_ + tau_off;
    v.layer_weight = d_layer_weights_ + slot;
    v.mode_strength = d_mode_strength_;
    v.rank = rank_;
    v.threshold_scale = (cfg.threshold_scale >= 0.0f) ? cfg.threshold_scale : default_threshold_scale_;
    return v;
}

DecensorGpuState::~DecensorGpuState() {
    free();
}

#if defined(__CUDACC__) || defined(__HIPCC__)

void DecensorGpuState::free() {
    if (d_directions_ != nullptr) {
        (void)cudaFree(d_directions_);
        d_directions_ = nullptr;
    }
    if (d_thresholds_ != nullptr) {
        (void)cudaFree(d_thresholds_);
        d_thresholds_ = nullptr;
    }
    if (d_layer_weights_ != nullptr) {
        (void)cudaFree(d_layer_weights_);
        d_layer_weights_ = nullptr;
    }
    if (d_mode_strength_ != nullptr) {
        (void)cudaFree(d_mode_strength_);
        d_mode_strength_ = nullptr;
    }
    last_mode_strength_ = -1.0f;
    dim_ = 0;
    num_blocks_ = 0;
    num_hotspots_ = 0;
    rank_ = 0;
    default_think_strength_ = 1.0f;
    default_answer_strength_ = 1.2f;
    default_threshold_scale_ = 1.0f;
    block_to_slot_.clear();
    layer_weights_.clear();
    uploaded_ = false;
}

bool DecensorGpuState::upload(const DecensorMap& map, cudaStream_t stream) {
    free();

    if (!map.is_loaded() || map.rank > MAX_RANK) {
        return false;
    }
    const size_t expected_dirs =
        static_cast<size_t>(map.num_hotspots) * static_cast<size_t>(map.rank) * static_cast<size_t>(map.dim);
    const size_t expected_taus =
        static_cast<size_t>(map.num_hotspots) * static_cast<size_t>(map.rank);
    const size_t expected_weights = static_cast<size_t>(map.num_hotspots);
    if (map.directions.size() != expected_dirs ||
        map.thresholds.size() != expected_taus ||
        map.layer_weights.size() != expected_weights ||
        static_cast<int>(map.block_to_slot.size()) != map.num_blocks) {
        return false;
    }

    const size_t dirs_bytes = expected_dirs * sizeof(float);
    const size_t taus_bytes = expected_taus * sizeof(float);
    const size_t weights_bytes = expected_weights * sizeof(float);

    if (cudaMalloc(reinterpret_cast<void**>(&d_directions_), dirs_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_thresholds_), taus_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_layer_weights_), weights_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_mode_strength_), sizeof(float)) != cudaSuccess) {
        free();
        return false;
    }

    const float init_mode_s = map.default_answer_strength;
    if (cudaMemcpyAsync(d_directions_, map.directions.data(), dirs_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_thresholds_, map.thresholds.data(), taus_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_layer_weights_, map.layer_weights.data(), weights_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_mode_strength_, &init_mode_s, sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        free();
        return false;
    }
    last_mode_strength_ = init_mode_s;

    dim_ = map.dim;
    num_blocks_ = map.num_blocks;
    num_hotspots_ = map.num_hotspots;
    rank_ = map.rank;
    default_think_strength_ = map.default_think_strength;
    default_answer_strength_ = map.default_answer_strength;
    default_threshold_scale_ = map.default_threshold_scale;
    block_to_slot_ = map.block_to_slot;
    layer_weights_ = map.layer_weights;
    uploaded_ = true;
    return true;
}

void DecensorGpuState::launch_apply_bf16(
    void* d_x_bf16,
    int M,
    int block_idx,
    bool in_think_mode,
    const DecensorConfig& cfg,
    cudaStream_t stream) const
{
    if (d_x_bf16 == nullptr) {
        return;
    }
    int slot = -1;
    float base_strength = 0.0f;
    float eff_tau_scale = 1.0f;
    if (!prepare_launch(M, block_idx, in_think_mode, cfg, slot, base_strength, eff_tau_scale)) {
        return;
    }

    const size_t dir_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_) * static_cast<size_t>(dim_);
    const size_t tau_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_);

    nemochonk_decensor_project_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(d_x_bf16),
        d_directions_ + dir_off,
        d_thresholds_ + tau_off,
        d_layer_weights_ + slot,
        M,
        dim_,
        rank_,
        base_strength,
        eff_tau_scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void DecensorGpuState::launch_apply_f32(
    float* d_x_f32,
    int M,
    int block_idx,
    bool in_think_mode,
    const DecensorConfig& cfg,
    cudaStream_t stream) const
{
    if (d_x_f32 == nullptr) {
        return;
    }
    int slot = -1;
    float base_strength = 0.0f;
    float eff_tau_scale = 1.0f;
    if (!prepare_launch(M, block_idx, in_think_mode, cfg, slot, base_strength, eff_tau_scale)) {
        return;
    }

    const size_t dir_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_) * static_cast<size_t>(dim_);
    const size_t tau_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_);

    nemochonk_decensor_project_kernel<float><<<M, 256, 0, stream>>>(
        d_x_f32,
        d_directions_ + dir_off,
        d_thresholds_ + tau_off,
        d_layer_weights_ + slot,
        M,
        dim_,
        rank_,
        base_strength,
        eff_tau_scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

float DecensorGpuState::effective_mode_strength(bool in_think_mode, const DecensorConfig& cfg) const noexcept {
    if (!uploaded_) {
        return 0.0f;
    }
    const float mode_s = in_think_mode
        ? (cfg.think_strength >= 0.0f ? cfg.think_strength : default_think_strength_)
        : (cfg.answer_strength >= 0.0f ? cfg.answer_strength : default_answer_strength_);
    return (cfg.strength_scale > 0.0f && mode_s > 0.0f) ? (cfg.strength_scale * mode_s) : 0.0f;
}

void DecensorGpuState::set_think_mode(bool in_think_mode, const DecensorConfig& cfg, cudaStream_t stream) {
    if (!uploaded_ || d_mode_strength_ == nullptr) {
        return;
    }
    const float eff = effective_mode_strength(in_think_mode, cfg);
    if (eff == last_mode_strength_) {
        return;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_mode_strength_, &eff, sizeof(float), cudaMemcpyHostToDevice, stream));
    last_mode_strength_ = eff;
}

void DecensorGpuState::launch_apply_wide_res_f32(
    float* d_streams_f32,
    int M,
    int num_residuals,
    int block_idx,
    const DecensorConfig& cfg,
    cudaStream_t stream,
    int read_limit_m,
    const float* d_row_mode_strength,
    int mode_stride) const
{
    const float* mode_ptr = (d_row_mode_strength != nullptr) ? d_row_mode_strength : d_mode_strength_;
    const int eff_stride = (d_row_mode_strength != nullptr && mode_stride != 0) ? 1 : 0;
    if (!uploaded_ || d_streams_f32 == nullptr || mode_ptr == nullptr ||
        M <= 0 || num_residuals <= 0) {
        return;
    }
    if (block_idx < 0 || block_idx >= num_blocks_) {
        return;
    }
    const int slot = block_to_slot_[static_cast<size_t>(block_idx)];
    if (slot < 0 || slot >= num_hotspots_) {
        return;
    }
    const int eff_m = (read_limit_m >= 0) ? ((read_limit_m < M) ? read_limit_m : M) : M;
    if (eff_m <= 0) {
        return;
    }
    const float eff_tau_scale = (cfg.threshold_scale >= 0.0f) ? cfg.threshold_scale : default_threshold_scale_;
    const size_t dir_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_) * static_cast<size_t>(dim_);
    const size_t tau_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_);

    nemochonk_decensor_wide_res_f32_kernel<<<eff_m, 256, 0, stream>>>(
        d_streams_f32,
        d_directions_ + dir_off,
        d_thresholds_ + tau_off,
        d_layer_weights_ + slot,
        mode_ptr,
        eff_m,
        num_residuals,
        dim_,
        rank_,
        eff_tau_scale,
        eff_stride);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void DecensorGpuState::launch_apply_wide_res_fp24(
    uint16_t* d_stream_hi,
    uint8_t* d_stream_lo,
    int M,
    int num_residuals,
    int block_idx,
    const DecensorConfig& cfg,
    cudaStream_t stream,
    int read_limit_m,
    const float* d_row_mode_strength,
    int mode_stride) const
{
    const float* mode_ptr = (d_row_mode_strength != nullptr) ? d_row_mode_strength : d_mode_strength_;
    const int eff_stride = (d_row_mode_strength != nullptr && mode_stride != 0) ? 1 : 0;
    if (!uploaded_ || d_stream_hi == nullptr || d_stream_lo == nullptr ||
        mode_ptr == nullptr || M <= 0 || num_residuals <= 0) {
        return;
    }
    if (block_idx < 0 || block_idx >= num_blocks_) {
        return;
    }
    const int slot = block_to_slot_[static_cast<size_t>(block_idx)];
    if (slot < 0 || slot >= num_hotspots_) {
        return;
    }
    const int eff_m = (read_limit_m >= 0) ? ((read_limit_m < M) ? read_limit_m : M) : M;
    if (eff_m <= 0) {
        return;
    }
    const float eff_tau_scale = (cfg.threshold_scale >= 0.0f) ? cfg.threshold_scale : default_threshold_scale_;
    const size_t dir_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_) * static_cast<size_t>(dim_);
    const size_t tau_off = static_cast<size_t>(slot) * static_cast<size_t>(rank_);
    const float* dirs = d_directions_ + dir_off;
    const float* taus = d_thresholds_ + tau_off;

    // The register-buffered path needs dim == TILES * 1024 (TILES <= 4),
    // num_residuals <= 4, and vector-aligned bases: uint2 (8 B) on `hi`,
    // uint32_t (4 B) on `lo`, float4 (16 B) on the direction rows.
    const bool vec_ok =
        (dim_ > 0) && ((dim_ & 1023) == 0) && (dim_ <= 4096) &&
        (num_residuals >= 1) && (num_residuals <= 4) &&
        ((reinterpret_cast<uintptr_t>(d_stream_hi) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_stream_lo) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dirs) & 15u) == 0u);

#define NEFON_DECENSOR_FP24_LAUNCH(TILES_V, RES_V)                             \
    nemochonk_decensor_wide_res_fp24_buf_kernel<TILES_V, RES_V>                \
        <<<eff_m, 256, 0, stream>>>(d_stream_hi, d_stream_lo, dirs, taus,      \
                                    d_layer_weights_ + slot, mode_ptr,         \
                                    eff_m, rank_, eff_tau_scale, eff_stride)
#define NEFON_DECENSOR_FP24_RES_SWITCH(TILES_V)                 \
    switch (num_residuals) {                                    \
        case 1: NEFON_DECENSOR_FP24_LAUNCH(TILES_V, 1); break;  \
        case 2: NEFON_DECENSOR_FP24_LAUNCH(TILES_V, 2); break;  \
        case 3: NEFON_DECENSOR_FP24_LAUNCH(TILES_V, 3); break;  \
        default: NEFON_DECENSOR_FP24_LAUNCH(TILES_V, 4); break; \
    }

    bool launched = false;
    if (vec_ok) {
        launched = true;
        switch (dim_ >> 10) {
            case 1: NEFON_DECENSOR_FP24_RES_SWITCH(1); break;
            case 2: NEFON_DECENSOR_FP24_RES_SWITCH(2); break;
            case 3: NEFON_DECENSOR_FP24_RES_SWITCH(3); break;
            case 4: NEFON_DECENSOR_FP24_RES_SWITCH(4); break;
            default: launched = false; break;
        }
    }
#undef NEFON_DECENSOR_FP24_RES_SWITCH
#undef NEFON_DECENSOR_FP24_LAUNCH

    if (!launched) {
        nemochonk_decensor_wide_res_fp24_generic_kernel<<<eff_m, 256, 0, stream>>>(
            d_stream_hi,
            d_stream_lo,
            dirs,
            taus,
            d_layer_weights_ + slot,
            mode_ptr,
            eff_m,
            num_residuals,
            dim_,
            rank_,
            eff_tau_scale,
            eff_stride);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

#else // CPU-only host compilation (no CUDA/HIP device compiler)

void DecensorGpuState::free() {
    d_directions_ = nullptr;
    d_thresholds_ = nullptr;
    d_layer_weights_ = nullptr;
    d_mode_strength_ = nullptr;
    last_mode_strength_ = -1.0f;
    dim_ = 0;
    num_blocks_ = 0;
    num_hotspots_ = 0;
    rank_ = 0;
    default_think_strength_ = 1.0f;
    default_answer_strength_ = 1.2f;
    default_threshold_scale_ = 1.0f;
    block_to_slot_.clear();
    layer_weights_.clear();
    uploaded_ = false;
}

bool DecensorGpuState::upload(const DecensorMap& /*map*/, cudaStream_t /*stream*/) {
    return false;
}

void DecensorGpuState::set_think_mode(bool /*in_think_mode*/, const DecensorConfig& /*cfg*/, cudaStream_t /*stream*/) {}

void DecensorGpuState::launch_apply_bf16(
    void* /*d_x_bf16*/,
    int /*M*/,
    int /*block_idx*/,
    bool /*in_think_mode*/,
    const DecensorConfig& /*cfg*/,
    cudaStream_t /*stream*/) const
{}

void DecensorGpuState::launch_apply_f32(
    float* /*d_x_f32*/,
    int /*M*/,
    int /*block_idx*/,
    bool /*in_think_mode*/,
    const DecensorConfig& /*cfg*/,
    cudaStream_t /*stream*/) const
{}

void DecensorGpuState::launch_apply_wide_res_f32(
    float* /*d_streams_f32*/,
    int /*M*/,
    int /*num_residuals*/,
    int /*block_idx*/,
    const DecensorConfig& /*cfg*/,
    cudaStream_t /*stream*/,
    int /*read_limit_m*/) const
{}

void DecensorGpuState::launch_apply_wide_res_fp24(
    uint16_t* /*d_stream_hi*/,
    uint8_t* /*d_stream_lo*/,
    int /*M*/,
    int /*num_residuals*/,
    int /*block_idx*/,
    const DecensorConfig& /*cfg*/,
    cudaStream_t /*stream*/,
    int /*read_limit_m*/) const
{}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace nemochonk
} // namespace hf
