#pragma once

// EXPDEC: LDS / shared-memory activation staging for the grouped MoE verify
// kernels. Opt-in: NEFON_EXPDEC=1 (default off = byte-identical default kernel).
//
// The grouped verify kernels tile a verify window of M = 2..8 tokens per expert
// (`cnt <= 8` rows per tile). One CTA owns a single tile and 8 output-row groups
// (`hw = threadIdx.x >> 4`), and every one of those 8 groups re-reads the *same*
// `cnt` activation rows from global memory for the group of 32 weights it is
// dequantising. That is 8x redundant global traffic on the exact path that runs
// once per expert per verify step.
//
// EXPDEC stages the active group's activations into LDS once per 16-group chunk
// (16 x 32 = 512 floats per row) and then runs the identical dot products out of
// shared memory. Values, order of accumulation and the 32-wide dequant group are
// unchanged, so the result is bit-exact: this is a memory-traffic optimisation,
// not a numerical one.
//
// Layout contract (shared by the kernel and the CPU parity test):
//   element (row r, column j) lives at float index r * STRIDE + j,
//   STRIDE = CHUNK_GROUPS * GROUP_K + PAD = 516 floats = 2064 B.
// The 4-float pad shifts consecutive rows by 4 banks (516 mod 32 = 4), so the 8
// row groups of a CTA never collide on a bank for the same column - padded rows
// are the whole point of the "+PAD" and the unit test asserts it.
//
// Header-only and CUDA-free (plain floats, no __shared__): the launcher uses the
// same constants via `lds_index()` / `max_lds_floats()`.

#include <cstddef>
#include <cstdint>

namespace hf::expdec {

// The address helper below is used by the LDS-staged MoE kernels, so it must be
// callable from device code; the CPU unit test consumes the same header without
// any CUDA/HIP compiler in sight.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define NEFON_EXPDEC_HD __host__ __device__
#else
#define NEFON_EXPDEC_HD
#endif

inline constexpr int GROUP_K      = 32;  // ggml dequant/dot group width
inline constexpr int CHUNK_GROUPS = 16;  // groups staged per __syncthreads()
inline constexpr int CHUNK_ELEMS  = CHUNK_GROUPS * GROUP_K; // 512 floats per row
inline constexpr int PAD          = 4;   // floats of row padding (bank shift)
inline constexpr int STRIDE       = CHUNK_ELEMS + PAD;      // 516 floats per row
inline constexpr int TILE_ROWS    = 8;   // M = 2..8 token verify window
inline constexpr int MAX_LDS_FLOATS = TILE_ROWS * STRIDE;   // 4128 floats

// Byte offset of the row start modulo the 32-bank pattern; rows are then
// bank-disjoint as long as rows * BANK_SHIFT <= 32.
inline constexpr int BANK_SHIFT = STRIDE % 32; // 4

// Shared-memory bytes a tile needs for `rows` activation rows.
inline constexpr size_t lds_bytes(int rows) {
    return (rows <= 0) ? 0 : static_cast<size_t>(rows) * STRIDE * sizeof(float);
}

// Elements staged for `rows` rows (the __shared__ array size).
inline constexpr int lds_floats(int rows) {
    return (rows <= 0) ? 0 : rows * STRIDE;
}

// Bank-conflict-free staging is possible while the padded rows stay inside the
// 32-bank window. rows <= 8 holds for every verify window this engine runs.
inline constexpr bool bank_conflict_free(int rows) {
    return rows > 0 && rows <= TILE_ROWS && rows * BANK_SHIFT <= 32;
}

// Index of element (row, column-within-chunk) inside the staged slab.
NEFON_EXPDEC_HD inline int lds_index(int row, int j_in_chunk) noexcept {
    return row * STRIDE + j_in_chunk;
}

// Number of 512-element chunks needed to walk `dim` columns.
inline int chunk_count(int dim) noexcept {
    return (dim <= 0) ? 0 : (dim + CHUNK_ELEMS - 1) / CHUNK_ELEMS;
}

// Whole groups inside `chunk_idx` for a `dim`-wide row (the last chunk may be
// partial, and no chunk ever holds more than CHUNK_GROUPS groups).
inline int groups_in_chunk(int dim, int chunk_idx) noexcept {
    if (dim <= 0 || chunk_idx < 0) return 0;
    const int first = chunk_idx * CHUNK_ELEMS;
    if (first >= dim) return 0;
    const int remain = dim - first;
    const int groups = (remain + GROUP_K - 1) / GROUP_K;
    return (groups > CHUNK_GROUPS) ? CHUNK_GROUPS : groups;
}

// Elements staged for chunk `chunk_idx` (whole groups only; a partial tail group
// is padded with zeros so the dot product over 32 lanes stays well defined).
inline int chunk_elems(int dim, int chunk_idx) noexcept {
    return groups_in_chunk(dim, chunk_idx) * GROUP_K;
}

// --- CPU mirror of the kernel staging step -----------------------------------
// Copies `n_rows` activation rows (`rows[r] + dim_base`, `dim` wide) into the
// staged slab using the exact GPU address formula. Columns past `dim` are zero
// filled. Returns the number of elements touched (rows * chunk_elems).
inline int stage_chunk(const float* const* rows, int n_rows,
                       int dim, int chunk_idx, float* staged) noexcept {
    if (rows == nullptr || staged == nullptr || n_rows <= 0 || n_rows > TILE_ROWS) return 0;
    const int elems = chunk_elems(dim, chunk_idx);
    if (elems <= 0) return 0;
    const int dim_base = chunk_idx * CHUNK_ELEMS;
    for (int r = 0; r < n_rows; ++r) {
        float* dst = staged + lds_index(r, 0);
        const float* src = rows[r] + dim_base;
        const int avail = (dim > dim_base) ? (dim - dim_base) : 0;
        for (int j = 0; j < elems; ++j) dst[j] = (j < avail) ? src[j] : 0.0f;
    }
    return n_rows * elems;
}

// Reference 32-wide dot product in a fixed accumulation order.
inline float dot32(const float* w, const float* x) noexcept {
    float acc = 0.0f;
    for (int i = 0; i < GROUP_K; ++i) acc += w[i] * x[i];
    return acc;
}

// Same dot, reading the activation group out of the staged slab.
inline float dot32_staged(const float* w, const float* staged, int row, int group_in_chunk) noexcept {
    return dot32(w, staged + lds_index(row, group_in_chunk * GROUP_K));
}

// Same dot, reading the activation group straight from global rows (default path).
inline float dot32_global(const float* w, const float* row, int dim_base,
                          int group_in_chunk) noexcept {
    return dot32(w, row + dim_base + group_in_chunk * GROUP_K);
}

} // namespace hf::expdec

#undef NEFON_EXPDEC_HD
