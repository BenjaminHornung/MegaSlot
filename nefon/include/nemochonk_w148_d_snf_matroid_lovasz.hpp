#pragma once

// Wave-148-D (V23-C / V23-B1 / V23-B2):
//   - Pillar 1 (V23-C):  Exact Integer-Lattice HNF / SNF gfx1100 32-Bank LDS &
//                        24-Channel GDDR6 Zero-Conflict Compiler Verifier over Z
//                        (ZERO floats, checked __int128 arithmetic, Bareiss det,
//                        canonical row Hermite Normal Form U*A=H, Smith Normal
//                        Form U*A*V=S with divisibility chain s_i | s_{i+1},
//                        exact |ker(A mod M)| = prod_i gcd(s_i, M), joint zero-
//                        conflict iff square full-rank and gcd(|det(A)|, 96)==1).
//   - Pillar 2 (V23-B1): Exact Edmonds / Frank (1981) Weighted Matroid-
//                        Intersection Dual-GPU Co-Scheduler (lexicographic
//                        (cost, hops) SPFA exchange graph for Partition M1
//                        intersected with Transversal or Graphic M2, plus
//                        greedy baseline and pruned exhaustive oracle).
//   - Pillar 3 (V23-B2): Exact Continuous Lovasz-Extension Submodular B=4
//                        Cache Selector (telescoping marginal-gain extension &
//                        subgradient, weighted diminishing-returns coverage,
//                        Nemhauser (1-1/e) greedy vs naive modular Top-K, and
//                        projected-subgradient SFM with superlevel rounding).
//
// Header-only C++20, ZERO CUDA/HIP dependencies, NO <regex>.
// All new flags default OFF ("0").

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w148d {

// =============================================================================
// Exact 128-bit integer aliases (-Wpedantic clean via __extension__)
// =============================================================================
__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

inline constexpr i128 i128_max() noexcept {
    return static_cast<i128>((~static_cast<u128>(0)) >> 1);
}

inline constexpr i128 i128_min() noexcept {
    return static_cast<i128>(static_cast<u128>(1) << 127);
}

inline constexpr u128 u128_max() noexcept {
    return ~static_cast<u128>(0);
}

inline std::string u128_to_string(u128 v) {
    if (v == 0) return "0";
    std::string out;
    while (v > 0) {
        const unsigned digit = static_cast<unsigned>(v % static_cast<u128>(10));
        out.push_back(static_cast<char>('0' + digit));
        v /= static_cast<u128>(10);
    }
    std::reverse(out.begin(), out.end());
    return out;
}

inline std::string i128_to_string(i128 v) {
    if (v >= 0) return u128_to_string(static_cast<u128>(v));
    const u128 mag = static_cast<u128>(0) - static_cast<u128>(v);
    return "-" + u128_to_string(mag);
}

// =============================================================================
// Deterministic SplitMix64 PRNG (zero global state, exact cross-platform)
// =============================================================================
inline constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class SplitMix64 {
public:
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    constexpr double next_float() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    constexpr double next_uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_float();
    }

    constexpr uint64_t next_int(uint64_t bound) noexcept {
        if (bound <= 1ULL) return 0ULL;
        const uint64_t threshold = (0ULL - bound) % bound;
        for (;;) {
            const uint64_t r = next_u64();
            if (r >= threshold) return r % bound;
        }
    }

private:
    uint64_t state_;
};

// =============================================================================
// Pillar 1 — V23-C: Exact Integer-Lattice HNF / SNF Verifier over Z
//                   (ZERO floating-point operations; overflow-guarded i128!)
// =============================================================================

inline constexpr bool checked_neg_i128(i128 a, i128& out) noexcept {
    if (a == i128_min()) return false;
    out = -a;
    return true;
}

inline constexpr bool checked_add_i128(i128 a, i128 b, i128& out) noexcept {
    if (b > 0 && a > i128_max() - b) return false;
    if (b < 0 && a < i128_min() - b) return false;
    out = a + b;
    return true;
}

inline constexpr bool checked_sub_i128(i128 a, i128 b, i128& out) noexcept {
    if (b < 0 && a > i128_max() + b) return false;
    if (b > 0 && a < i128_min() + b) return false;
    out = a - b;
    return true;
}

inline constexpr bool checked_mul_u128(u128 a, u128 b, u128& out) noexcept {
    if (a != 0 && b > u128_max() / a) return false;
    out = a * b;
    return true;
}

inline constexpr bool checked_mul_i128(i128 a, i128 b, i128& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    const bool neg = (a < 0) != (b < 0);
    const u128 ua = (a < 0) ? (static_cast<u128>(0) - static_cast<u128>(a)) : static_cast<u128>(a);
    const u128 ub = (b < 0) ? (static_cast<u128>(0) - static_cast<u128>(b)) : static_cast<u128>(b);
    u128 prod = 0;
    if (!checked_mul_u128(ua, ub, prod)) return false;
    const u128 max_pos = static_cast<u128>(i128_max());
    if (!neg) {
        if (prod > max_pos) return false;
        out = static_cast<i128>(prod);
        return true;
    }
    const u128 max_neg = max_pos + static_cast<u128>(1);
    if (prod > max_neg) return false;
    if (prod == max_neg) {
        out = i128_min();
        return true;
    }
    out = -static_cast<i128>(prod);
    return true;
}

inline constexpr u128 abs_u128(i128 a) noexcept {
    return (a < 0) ? (static_cast<u128>(0) - static_cast<u128>(a)) : static_cast<u128>(a);
}

inline constexpr u128 gcd_u128(u128 a, u128 b) noexcept {
    while (b != 0) {
        const u128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Mathematical floor division q = floor(a / b) for b != 0, matching Python //.
// Guarantees when b > 0: 0 <= a - q*b < b.
inline constexpr bool checked_floor_div_i128(i128 a, i128 b, i128& out) noexcept {
    if (b == 0) return false;
    if (a == i128_min() && b == static_cast<i128>(-1)) return false;
    i128 q = a / b;
    const i128 r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        if (q == i128_min()) return false;
        q -= 1;
    }
    out = q;
    return true;
}

inline constexpr i128 mod_pos_i128(i128 a, uint32_t m) noexcept {
    const i128 mod = static_cast<i128>(m);
    i128 r = a % mod;
    if (r < 0) r += mod;
    return r;
}

struct EgcdResult {
    bool ok = false;
    i128 g = 0;
    i128 x = 0;
    i128 y = 0;
};

// Exact extended Euclidean algorithm over i128 with overflow guards.
// Guarantees g >= 0 and a * x + b * y == g.
inline constexpr EgcdResult egcd_i128(i128 a, i128 b) noexcept {
    EgcdResult res{};
    i128 old_r = a, r = b;
    i128 old_s = 1, s = 0;
    i128 old_t = 0, t = 1;
    while (r != 0) {
        i128 q = 0;
        if (!checked_floor_div_i128(old_r, r, q)) return res;

        i128 qr = 0, qs = 0, qt = 0;
        i128 next_r = 0, next_s = 0, next_t = 0;
        if (!checked_mul_i128(q, r, qr) || !checked_sub_i128(old_r, qr, next_r)) return res;
        if (!checked_mul_i128(q, s, qs) || !checked_sub_i128(old_s, qs, next_s)) return res;
        if (!checked_mul_i128(q, t, qt) || !checked_sub_i128(old_t, qt, next_t)) return res;

        old_r = r;
        r = next_r;
        old_s = s;
        s = next_s;
        old_t = t;
        t = next_t;
    }
    if (old_r < 0) {
        if (!checked_neg_i128(old_r, old_r) ||
            !checked_neg_i128(old_s, old_s) ||
            !checked_neg_i128(old_t, old_t)) {
            return res;
        }
    }
    res.ok = true;
    res.g = old_r;
    res.x = old_s;
    res.y = old_t;
    return res;
}

inline constexpr size_t kMaxLatticeDim = 8;

struct IntMatrix {
    size_t rows = 0;
    size_t cols = 0;
    std::array<std::array<i128, kMaxLatticeDim>, kMaxLatticeDim> data{};

    static constexpr IntMatrix identity(size_t n) noexcept {
        IntMatrix m{};
        m.rows = n;
        m.cols = n;
        for (size_t i = 0; i < n; ++i) {
            m.data[i][i] = 1;
        }
        return m;
    }

    static constexpr IntMatrix zeros(size_t r, size_t c) noexcept {
        IntMatrix m{};
        m.rows = r;
        m.cols = c;
        return m;
    }

    static IntMatrix from_initializer(std::initializer_list<std::initializer_list<i128>> init) noexcept {
        IntMatrix m{};
        m.rows = init.size();
        size_t r = 0;
        for (const auto& row : init) {
            if (r == 0) m.cols = row.size();
            if (r >= kMaxLatticeDim) break;
            size_t c = 0;
            for (i128 v : row) {
                if (c >= kMaxLatticeDim) break;
                m.data[r][c] = v;
                ++c;
            }
            ++r;
        }
        return m;
    }

    static IntMatrix from_2x2(i128 a00, i128 a01, i128 a10, i128 a11) noexcept {
        IntMatrix m{};
        m.rows = 2;
        m.cols = 2;
        m.data[0][0] = a00;
        m.data[0][1] = a01;
        m.data[1][0] = a10;
        m.data[1][1] = a11;
        return m;
    }

    constexpr bool valid() const noexcept {
        return rows >= 1 && rows <= kMaxLatticeDim && cols >= 1 && cols <= kMaxLatticeDim;
    }

    constexpr bool operator==(const IntMatrix& o) const noexcept {
        if (rows != o.rows || cols != o.cols) return false;
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                if (data[i][j] != o.data[i][j]) return false;
            }
        }
        return true;
    }

    constexpr i128& at(size_t r, size_t c) noexcept { return data[r][c]; }
    constexpr i128 at(size_t r, size_t c) const noexcept { return data[r][c]; }
};

inline constexpr bool mat_mul_exact(const IntMatrix& a, const IntMatrix& b, IntMatrix& out) noexcept {
    if (!a.valid() || !b.valid() || a.cols != b.rows) return false;
    IntMatrix c = IntMatrix::zeros(a.rows, b.cols);
    for (size_t i = 0; i < a.rows; ++i) {
        for (size_t k = 0; k < a.cols; ++k) {
            const i128 aik = a.data[i][k];
            if (aik == 0) continue;
            for (size_t j = 0; j < b.cols; ++j) {
                i128 prod = 0;
                i128 sum = 0;
                if (!checked_mul_i128(aik, b.data[k][j], prod)) return false;
                if (!checked_add_i128(c.data[i][j], prod, sum)) return false;
                c.data[i][j] = sum;
            }
        }
    }
    out = c;
    return true;
}

// Exact fraction-free Bareiss integer determinant over Z (zero floats!).
inline constexpr bool det_bareiss_exact(const IntMatrix& a, i128& out_det) noexcept {
    if (!a.valid() || a.rows != a.cols) return false;
    const size_t n = a.rows;
    IntMatrix m = a;
    i128 sign = 1;
    i128 prev_pivot = 1;
    for (size_t k = 0; k + 1 < n; ++k) {
        if (m.data[k][k] == 0) {
            size_t swap_r = n;
            for (size_t r = k + 1; r < n; ++r) {
                if (m.data[r][k] != 0) {
                    swap_r = r;
                    break;
                }
            }
            if (swap_r == n) {
                out_det = 0;
                return true;
            }
            for (size_t j = 0; j < n; ++j) {
                std::swap(m.data[k][j], m.data[swap_r][j]);
            }
            sign = -sign;
        }
        const i128 piv = m.data[k][k];
        for (size_t i = k + 1; i < n; ++i) {
            const i128 mik = m.data[i][k];
            for (size_t j = k + 1; j < n; ++j) {
                i128 p1 = 0, p2 = 0, num = 0;
                if (!checked_mul_i128(m.data[i][j], piv, p1)) return false;
                if (!checked_mul_i128(mik, m.data[k][j], p2)) return false;
                if (!checked_sub_i128(p1, p2, num)) return false;
                if (num % prev_pivot != 0) return false;
                m.data[i][j] = num / prev_pivot;
            }
            m.data[i][k] = 0;
        }
        prev_pivot = piv;
    }
    return checked_mul_i128(sign, m.data[n - 1][n - 1], out_det);
}

// Elementary unimodular row/column operations with strict overflow guards.
inline constexpr void row_swap(IntMatrix& m, IntMatrix& u, size_t r1, size_t r2) noexcept {
    if (r1 == r2) return;
    for (size_t j = 0; j < m.cols; ++j) std::swap(m.data[r1][j], m.data[r2][j]);
    for (size_t j = 0; j < u.cols; ++j) std::swap(u.data[r1][j], u.data[r2][j]);
}

inline constexpr bool row_neg(IntMatrix& m, IntMatrix& u, size_t r) noexcept {
    for (size_t j = 0; j < m.cols; ++j) {
        if (!checked_neg_i128(m.data[r][j], m.data[r][j])) return false;
    }
    for (size_t j = 0; j < u.cols; ++j) {
        if (!checked_neg_i128(u.data[r][j], u.data[r][j])) return false;
    }
    return true;
}

inline constexpr bool row_add(IntMatrix& m, IntMatrix& u, size_t dst, size_t src, i128 q) noexcept {
    if (q == 0) return true;
    for (size_t j = 0; j < m.cols; ++j) {
        i128 prod = 0, sum = 0;
        if (!checked_mul_i128(q, m.data[src][j], prod)) return false;
        if (!checked_add_i128(m.data[dst][j], prod, sum)) return false;
        m.data[dst][j] = sum;
    }
    for (size_t j = 0; j < u.cols; ++j) {
        i128 prod = 0, sum = 0;
        if (!checked_mul_i128(q, u.data[src][j], prod)) return false;
        if (!checked_add_i128(u.data[dst][j], prod, sum)) return false;
        u.data[dst][j] = sum;
    }
    return true;
}

inline constexpr bool row_unimodular_2x2(IntMatrix& m, IntMatrix& u,
                                         size_t r1, size_t r2,
                                         i128 a, i128 b, i128 c, i128 d) noexcept {
    // Verify a*d - b*c == 1 with overflow guards.
    i128 ad = 0, bc = 0, det = 0;
    if (!checked_mul_i128(a, d, ad) || !checked_mul_i128(b, c, bc) ||
        !checked_sub_i128(ad, bc, det) || det != 1) {
        return false;
    }
    for (size_t j = 0; j < m.cols; ++j) {
        const i128 x = m.data[r1][j];
        const i128 y = m.data[r2][j];
        i128 ax = 0, by = 0, cx = 0, dy = 0, n1 = 0, n2 = 0;
        if (!checked_mul_i128(a, x, ax) || !checked_mul_i128(b, y, by) ||
            !checked_add_i128(ax, by, n1) ||
            !checked_mul_i128(c, x, cx) || !checked_mul_i128(d, y, dy) ||
            !checked_add_i128(cx, dy, n2)) {
            return false;
        }
        m.data[r1][j] = n1;
        m.data[r2][j] = n2;
    }
    for (size_t j = 0; j < u.cols; ++j) {
        const i128 x = u.data[r1][j];
        const i128 y = u.data[r2][j];
        i128 ax = 0, by = 0, cx = 0, dy = 0, n1 = 0, n2 = 0;
        if (!checked_mul_i128(a, x, ax) || !checked_mul_i128(b, y, by) ||
            !checked_add_i128(ax, by, n1) ||
            !checked_mul_i128(c, x, cx) || !checked_mul_i128(d, y, dy) ||
            !checked_add_i128(cx, dy, n2)) {
            return false;
        }
        u.data[r1][j] = n1;
        u.data[r2][j] = n2;
    }
    return true;
}

inline constexpr void col_swap(IntMatrix& m, IntMatrix& v, size_t c1, size_t c2) noexcept {
    if (c1 == c2) return;
    for (size_t i = 0; i < m.rows; ++i) std::swap(m.data[i][c1], m.data[i][c2]);
    for (size_t i = 0; i < v.rows; ++i) std::swap(v.data[i][c1], v.data[i][c2]);
}

inline constexpr bool col_add(IntMatrix& m, IntMatrix& v, size_t dst, size_t src, i128 q) noexcept {
    if (q == 0) return true;
    for (size_t i = 0; i < m.rows; ++i) {
        i128 prod = 0, sum = 0;
        if (!checked_mul_i128(q, m.data[i][src], prod)) return false;
        if (!checked_add_i128(m.data[i][dst], prod, sum)) return false;
        m.data[i][dst] = sum;
    }
    for (size_t i = 0; i < v.rows; ++i) {
        i128 prod = 0, sum = 0;
        if (!checked_mul_i128(q, v.data[i][src], prod)) return false;
        if (!checked_add_i128(v.data[i][dst], prod, sum)) return false;
        v.data[i][dst] = sum;
    }
    return true;
}

inline constexpr bool col_unimodular_2x2(IntMatrix& m, IntMatrix& v,
                                         size_t c1, size_t c2,
                                         i128 a, i128 b, i128 c, i128 d) noexcept {
    i128 ad = 0, bc = 0, det = 0;
    if (!checked_mul_i128(a, d, ad) || !checked_mul_i128(b, c, bc) ||
        !checked_sub_i128(ad, bc, det) || det != 1) {
        return false;
    }
    for (size_t i = 0; i < m.rows; ++i) {
        const i128 x = m.data[i][c1];
        const i128 y = m.data[i][c2];
        i128 ax = 0, by = 0, cx = 0, dy = 0, n1 = 0, n2 = 0;
        if (!checked_mul_i128(a, x, ax) || !checked_mul_i128(b, y, by) ||
            !checked_add_i128(ax, by, n1) ||
            !checked_mul_i128(c, x, cx) || !checked_mul_i128(d, y, dy) ||
            !checked_add_i128(cx, dy, n2)) {
            return false;
        }
        m.data[i][c1] = n1;
        m.data[i][c2] = n2;
    }
    for (size_t i = 0; i < v.rows; ++i) {
        const i128 x = v.data[i][c1];
        const i128 y = v.data[i][c2];
        i128 ax = 0, by = 0, cx = 0, dy = 0, n1 = 0, n2 = 0;
        if (!checked_mul_i128(a, x, ax) || !checked_mul_i128(b, y, by) ||
            !checked_add_i128(ax, by, n1) ||
            !checked_mul_i128(c, x, cx) || !checked_mul_i128(d, y, dy) ||
            !checked_add_i128(cx, dy, n2)) {
            return false;
        }
        v.data[i][c1] = n1;
        v.data[i][c2] = n2;
    }
    return true;
}

struct HnfResult {
    bool ok = false;
    IntMatrix u{};
    IntMatrix h{};
    size_t rank = 0;
    std::array<size_t, kMaxLatticeDim> pivot_cols{};
};

// Exact Row Hermite Normal Form over Z:
//   Computes U (m x m, |det(U)| == 1) and upper-echelon H = U * A
//   with positive pivots H[r][pivot_cols[r]] > 0, zero below pivot, and
//   canonical reduced entries 0 <= H[i][pivot_cols[r]] < H[r][pivot_cols[r]] for i < r.
inline constexpr HnfResult hermite_normal_form_exact(const IntMatrix& a_in) noexcept {
    HnfResult res{};
    if (!a_in.valid()) return res;
    const size_t m = a_in.rows;
    const size_t n = a_in.cols;
    IntMatrix h = a_in;
    IntMatrix u = IntMatrix::identity(m);
    size_t piv_row = 0;

    for (size_t col = 0; col < n && piv_row < m; ++col) {
        size_t best_r = m;
        u128 best_abs = 0;
        for (size_t r = piv_row; r < m; ++r) {
            if (h.data[r][col] != 0) {
                const u128 av = abs_u128(h.data[r][col]);
                if (best_r == m || av < best_abs) {
                    best_r = r;
                    best_abs = av;
                }
            }
        }
        if (best_r == m) continue;

        row_swap(h, u, piv_row, best_r);
        if (h.data[piv_row][col] < 0) {
            if (!row_neg(h, u, piv_row)) return res;
        }

        for (size_t r = piv_row + 1; r < m; ++r) {
            if (h.data[r][col] == 0) continue;
            const i128 a = h.data[piv_row][col];
            const i128 b = h.data[r][col];
            if (b % a == 0) {
                i128 neg_q = 0;
                if (!checked_neg_i128(b / a, neg_q)) return res;
                if (!row_add(h, u, r, piv_row, neg_q)) return res;
            } else {
                const EgcdResult eg = egcd_i128(a, b);
                if (!eg.ok || eg.g <= 0) return res;
                i128 neg_bg = 0;
                if (!checked_neg_i128(b / eg.g, neg_bg)) return res;
                if (!row_unimodular_2x2(h, u, piv_row, r, eg.x, eg.y, neg_bg, a / eg.g)) return res;
            }
            if (h.data[r][col] != 0) return res;
            if (h.data[piv_row][col] < 0) {
                if (!row_neg(h, u, piv_row)) return res;
            }
        }

        const i128 piv = h.data[piv_row][col];
        if (piv <= 0) return res;
        for (size_t r = 0; r < piv_row; ++r) {
            if (h.data[r][col] != 0) {
                i128 q = 0, neg_q = 0;
                if (!checked_floor_div_i128(h.data[r][col], piv, q)) return res;
                if (!checked_neg_i128(q, neg_q)) return res;
                if (!row_add(h, u, r, piv_row, neg_q)) return res;
                if (h.data[r][col] < 0 || h.data[r][col] >= piv) return res;
            }
        }

        res.pivot_cols[piv_row] = col;
        ++piv_row;
    }

    res.ok = true;
    res.u = u;
    res.h = h;
    res.rank = piv_row;
    return res;
}

struct SnfResult {
    bool ok = false;
    IntMatrix u{};
    IntMatrix s{};
    IntMatrix v{};
    size_t rank = 0;
    std::array<i128, kMaxLatticeDim> inv_factors{};
};

// Exact Smith Normal Form over Z:
//   Computes U (m x m, |det(U)| == 1), V (n x n, |det(V)| == 1), and
//   diagonal S = U * A * V = diag(s_0, ..., s_{rank-1}, 0, ...)
//   with s_i > 0 and s_0 | s_1 | ... | s_{rank-1}.
inline constexpr SnfResult smith_normal_form_exact(const IntMatrix& a_in) noexcept {
    SnfResult res{};
    if (!a_in.valid()) return res;
    const size_t m = a_in.rows;
    const size_t n = a_in.cols;
    IntMatrix s = a_in;
    IntMatrix u = IntMatrix::identity(m);
    IntMatrix v = IntMatrix::identity(n);
    const size_t max_rank = (m < n) ? m : n;

    size_t rank = 0;
    for (size_t k = 0; k < max_rank; ++k) {
        size_t best_i = m;
        size_t best_j = n;
        u128 best_abs = 0;
        for (size_t i = k; i < m; ++i) {
            for (size_t j = k; j < n; ++j) {
                if (s.data[i][j] != 0) {
                    const u128 av = abs_u128(s.data[i][j]);
                    if (best_i == m || av < best_abs) {
                        best_i = i;
                        best_j = j;
                        best_abs = av;
                    }
                }
            }
        }
        if (best_i == m) break;

        row_swap(s, u, k, best_i);
        col_swap(s, v, k, best_j);
        if (s.data[k][k] < 0) {
            if (!row_neg(s, u, k)) return res;
        }

        constexpr int kMaxSnfIters = 1024;
        bool converged = false;
        for (int iter = 0; iter < kMaxSnfIters; ++iter) {
            // 1. Zero out column k below k.
            for (size_t i = k + 1; i < m; ++i) {
                if (s.data[i][k] == 0) continue;
                const i128 a = s.data[k][k];
                const i128 b = s.data[i][k];
                if (b % a == 0) {
                    i128 neg_q = 0;
                    if (!checked_neg_i128(b / a, neg_q)) return res;
                    if (!row_add(s, u, i, k, neg_q)) return res;
                } else {
                    const EgcdResult eg = egcd_i128(a, b);
                    if (!eg.ok || eg.g <= 0) return res;
                    i128 neg_bg = 0;
                    if (!checked_neg_i128(b / eg.g, neg_bg)) return res;
                    if (!row_unimodular_2x2(s, u, k, i, eg.x, eg.y, neg_bg, a / eg.g)) return res;
                }
                if (s.data[k][k] < 0) {
                    if (!row_neg(s, u, k)) return res;
                }
            }

            // 2. Zero out row k right of k.
            for (size_t j = k + 1; j < n; ++j) {
                if (s.data[k][j] == 0) continue;
                const i128 a = s.data[k][k];
                const i128 b = s.data[k][j];
                if (b % a == 0) {
                    i128 neg_q = 0;
                    if (!checked_neg_i128(b / a, neg_q)) return res;
                    if (!col_add(s, v, j, k, neg_q)) return res;
                } else {
                    const EgcdResult eg = egcd_i128(a, b);
                    if (!eg.ok || eg.g <= 0) return res;
                    i128 neg_bg = 0;
                    if (!checked_neg_i128(b / eg.g, neg_bg)) return res;
                    if (!col_unimodular_2x2(s, v, k, j, eg.x, eg.y, neg_bg, a / eg.g)) return res;
                }
                if (s.data[k][k] < 0) {
                    if (!row_neg(s, u, k)) return res;
                }
            }

            bool dirty = false;
            for (size_t i = k + 1; i < m; ++i) {
                if (s.data[i][k] != 0) dirty = true;
            }
            for (size_t j = k + 1; j < n; ++j) {
                if (s.data[k][j] != 0) dirty = true;
            }
            if (dirty) continue;

            // 3. Enforce divisibility of entire trailing submatrix [k+1:, k+1:] by S[k][k].
            const i128 piv = s.data[k][k];
            size_t bad_row = m;
            for (size_t i = k + 1; i < m && bad_row == m; ++i) {
                for (size_t j = k + 1; j < n; ++j) {
                    if (s.data[i][j] % piv != 0) {
                        bad_row = i;
                        break;
                    }
                }
            }
            if (bad_row != m) {
                if (!row_add(s, u, k, bad_row, 1)) return res;
                continue;
            }

            converged = true;
            break;
        }
        if (!converged) return res;

        if (s.data[k][k] < 0) {
            if (!row_neg(s, u, k)) return res;
        }
        if (s.data[k][k] <= 0) return res;
        res.inv_factors[rank] = s.data[k][k];
        ++rank;
    }

    res.ok = true;
    res.u = u;
    res.s = s;
    res.v = v;
    res.rank = rank;
    return res;
}

// Exact kernel cardinality |ker(A mod M)| = prod_{i=0..dim-1} gcd(s_i, M),
// where missing invariant factors beyond rank are 0 (gcd(0, M) = M).
inline constexpr bool snf_aliasing_multiplicity(const SnfResult& snf,
                                                size_t dim,
                                                uint32_t modulus,
                                                u128& out_mult) noexcept {
    if (!snf.ok || modulus == 0 || dim > kMaxLatticeDim) return false;
    u128 mult = 1;
    const u128 m = static_cast<u128>(modulus);
    for (size_t i = 0; i < dim; ++i) {
        const u128 s_i = (i < snf.rank) ? abs_u128(snf.inv_factors[i]) : static_cast<u128>(0);
        if (!checked_mul_u128(mult, gcd_u128(s_i, m), mult)) return false;
    }
    out_mult = mult;
    return true;
}

enum class LatticeVerdict : uint8_t {
    kInvalidOrOverflow = 0,
    kKillPower2BankAlias = 1,
    kWarnPartialLdsAlias = 2,
    kWarnGddr24ChannelAlias = 3,
    kGoZeroConflictCert = 4,
};

inline constexpr const char* lattice_verdict_name(LatticeVerdict v) noexcept {
    switch (v) {
        case LatticeVerdict::kKillPower2BankAlias: return "KILL_SNF_POWER2_BANK_ALIAS";
        case LatticeVerdict::kWarnPartialLdsAlias: return "WARN_SNF_PARTIAL_LDS_ALIAS";
        case LatticeVerdict::kWarnGddr24ChannelAlias: return "WARN_SNF_GDDR24_CHANNEL_ALIAS";
        case LatticeVerdict::kGoZeroConflictCert: return "GO_SNF_ZERO_CONFLICT_CERT";
        case LatticeVerdict::kInvalidOrOverflow:
        default: return "INVALID_OR_OVERFLOW";
    }
}

struct TileLatticeCertificate {
    bool ok = false;
    bool is_square_full_rank = false;
    size_t rows = 0;
    size_t cols = 0;
    size_t rank = 0;
    u128 abs_det = 0;
    u128 gcd_det_32 = 0;
    u128 gcd_det_24 = 0;
    u128 gcd_det_96 = 0;
    u128 snf_lds32_mult = 0;
    u128 snf_gddr24_mult = 0;
    std::array<i128, kMaxLatticeDim> inv_factors{};
    bool lds32_zero_conflict = false;
    bool gddr24_zero_conflict = false;
    bool joint_zero_conflict = false;
    LatticeVerdict verdict = LatticeVerdict::kInvalidOrOverflow;
};

// Exact gfx1100 32-bank LDS & RX 7900 XTX 24-channel GDDR6 conflict verifier.
// ZERO floating-point operations! Joint zero-conflict iff square full-rank and
// gcd(|det(A)|, 96) == 1 (where lcm(32, 24) == 96).
inline constexpr TileLatticeCertificate certify_gfx1100_tile_lattice(const IntMatrix& a) noexcept {
    TileLatticeCertificate cert{};
    if (!a.valid()) return cert;
    cert.rows = a.rows;
    cert.cols = a.cols;

    const SnfResult snf = smith_normal_form_exact(a);
    if (!snf.ok) return cert;

    cert.rank = snf.rank;
    cert.inv_factors = snf.inv_factors;

    // For A: Z^cols -> Z^rows, kernel dimension is cols.
    if (!snf_aliasing_multiplicity(snf, a.cols, 32u, cert.snf_lds32_mult)) return cert;
    if (!snf_aliasing_multiplicity(snf, a.cols, 24u, cert.snf_gddr24_mult)) return cert;

    cert.is_square_full_rank = (a.rows == a.cols) && (snf.rank == a.cols);
    if (a.rows == a.cols) {
        u128 prod = (snf.rank == a.cols) ? static_cast<u128>(1) : static_cast<u128>(0);
        if (snf.rank == a.cols) {
            for (size_t i = 0; i < snf.rank; ++i) {
                if (!checked_mul_u128(prod, abs_u128(snf.inv_factors[i]), prod)) return cert;
            }
        }
        cert.abs_det = prod;
    } else {
        cert.abs_det = 0;
    }

    cert.gcd_det_32 = gcd_u128(cert.abs_det, 32u);
    cert.gcd_det_24 = gcd_u128(cert.abs_det, 24u);
    cert.gcd_det_96 = gcd_u128(cert.abs_det, 96u);

    cert.lds32_zero_conflict = cert.is_square_full_rank &&
                               (cert.gcd_det_32 == 1u) &&
                               (cert.snf_lds32_mult == 1u);
    cert.gddr24_zero_conflict = cert.is_square_full_rank &&
                                (cert.gcd_det_24 == 1u) &&
                                (cert.snf_gddr24_mult == 1u);
    cert.joint_zero_conflict = cert.is_square_full_rank &&
                               (cert.gcd_det_96 == 1u) &&
                               (cert.snf_lds32_mult == 1u) &&
                               (cert.snf_gddr24_mult == 1u);

    if (cert.snf_lds32_mult >= 8u) {
        cert.verdict = LatticeVerdict::kKillPower2BankAlias;
    } else if (cert.snf_lds32_mult > 1u) {
        cert.verdict = LatticeVerdict::kWarnPartialLdsAlias;
    } else if (cert.snf_gddr24_mult > 1u) {
        cert.verdict = LatticeVerdict::kWarnGddr24ChannelAlias;
    } else if (cert.joint_zero_conflict) {
        cert.verdict = LatticeVerdict::kGoZeroConflictCert;
    } else {
        cert.verdict = LatticeVerdict::kWarnPartialLdsAlias;
    }

    cert.ok = true;
    return cert;
}

// Brute-force empirical simulator over ALL (t0, t1) in (Z/MZ)^2.
// Verifies uniform subgroup-coset multiplicity == |ker(A mod M)|.
inline bool empirical_lattice_multiplicity_2d(const IntMatrix& a,
                                              uint32_t modulus,
                                              uint32_t& out_mult,
                                              uint32_t& out_occupied,
                                              bool& out_uniform) {
    out_mult = 0;
    out_occupied = 0;
    out_uniform = false;
    if (a.rows != 2 || a.cols != 2 || modulus == 0 || modulus > 256) return false;
    const size_t sz = static_cast<size_t>(modulus) * static_cast<size_t>(modulus);
    std::vector<uint32_t> counts(sz, 0u);
    const i128 a00 = a.data[0][0], a01 = a.data[0][1];
    const i128 a10 = a.data[1][0], a11 = a.data[1][1];
    for (uint32_t t0 = 0; t0 < modulus; ++t0) {
        for (uint32_t t1 = 0; t1 < modulus; ++t1) {
            const uint32_t b0 = static_cast<uint32_t>(mod_pos_i128(a00 * t0 + a01 * t1, modulus));
            const uint32_t b1 = static_cast<uint32_t>(mod_pos_i128(a10 * t0 + a11 * t1, modulus));
            ++counts[static_cast<size_t>(b0) * modulus + b1];
        }
    }
    uint32_t first_nz = 0;
    uint32_t occ = 0;
    bool uniform = true;
    for (uint32_t c : counts) {
        if (c == 0) continue;
        ++occ;
        if (first_nz == 0) {
            first_nz = c;
        } else if (c != first_nz) {
            uniform = false;
        }
    }
    out_mult = first_nz;
    out_occupied = occ;
    out_uniform = uniform;
    return true;
}

inline uint32_t empirical_wave32_1d_conflicts(i128 stride, uint32_t modulus = 32u) {
    if (modulus == 0) return 0;
    std::vector<uint32_t> bins(modulus, 0u);
    uint32_t max_c = 0;
    for (uint32_t lane = 0; lane < modulus; ++lane) {
        const uint32_t b = static_cast<uint32_t>(mod_pos_i128(stride * lane, modulus));
        const uint32_t c = ++bins[b];
        if (c > max_c) max_c = c;
    }
    return max_c;
}

// =============================================================================
// Pillar 2 — V23-B1: Exact Edmonds / Frank (1981) Weighted Matroid-Intersection
//                    Dual-GPU Co-Scheduler
// =============================================================================

class PartitionMatroid {
public:
    PartitionMatroid(std::vector<size_t> groups, std::vector<size_t> caps)
        : groups_(std::move(groups)), caps_(std::move(caps)) {}

    bool is_independent(const std::vector<size_t>& subset) const {
        std::vector<size_t> cnt(caps_.size(), 0u);
        for (size_t e : subset) {
            if (e >= groups_.size()) return false;
            const size_t g = groups_[e];
            if (g >= caps_.size()) return false;
            if (++cnt[g] > caps_[g]) return false;
        }
        return true;
    }

    bool can_add(const std::vector<size_t>& subset, size_t x) const {
        if (x >= groups_.size()) return false;
        const size_t g = groups_[x];
        if (g >= caps_.size()) return false;
        size_t c = 0;
        for (size_t e : subset) {
            if (e < groups_.size() && groups_[e] == g) ++c;
        }
        return c < caps_[g];
    }

    void fundamental_circuit_members(const std::vector<size_t>& subset,
                                     size_t x,
                                     std::vector<size_t>& out) const {
        out.clear();
        if (can_add(subset, x)) return;
        const size_t gx = groups_[x];
        for (size_t y : subset) {
            if (y < groups_.size() && groups_[y] == gx) out.push_back(y);
        }
    }

    size_t group_of(size_t e) const noexcept { return groups_[e]; }
    size_t num_groups() const noexcept { return caps_.size(); }

private:
    std::vector<size_t> groups_;
    std::vector<size_t> caps_;
};

// Exact Transversal Matroid M(G) on bipartite graph (E, R; adj).
class TransversalMatroid {
public:
    TransversalMatroid(std::vector<std::vector<size_t>> adj_right, size_t n_right)
        : adj_(std::move(adj_right)), n_right_(n_right) {}

    bool find_matching(const std::vector<size_t>& subset,
                       std::vector<int>& match_r) const {
        match_r.assign(n_right_, -1);
        std::vector<uint8_t> visited(n_right_, 0u);
        for (size_t u : subset) {
            if (u >= adj_.size()) return false;
            std::fill(visited.begin(), visited.end(), 0u);
            if (!augment_dfs(u, visited, match_r)) return false;
        }
        return true;
    }

    bool is_independent(const std::vector<size_t>& subset) const {
        std::vector<int> match_r;
        return find_matching(subset, match_r);
    }

    bool exchange_info(const std::vector<size_t>& subset,
                       const std::vector<size_t>& candidates,
                       std::vector<size_t>& out_x2,
                       std::vector<std::vector<size_t>>& out_circuits) const {
        out_x2.clear();
        out_circuits.assign(adj_.size(), {});
        std::vector<int> match_r;
        if (!find_matching(subset, match_r)) return false;

        std::vector<uint8_t> visited_r(n_right_, 0u);
        std::vector<uint8_t> reached_l(adj_.size(), 0u);
        std::vector<size_t> bfs_q;
        bfs_q.reserve(adj_.size());
        std::vector<size_t> touched_l;
        touched_l.reserve(adj_.size());

        for (size_t x : candidates) {
            if (x >= adj_.size()) return false;
            std::fill(visited_r.begin(), visited_r.end(), 0u);
            bfs_q.clear();
            touched_l.clear();
            bool can_augment = false;

            for (size_t r : adj_[x]) {
                if (r >= n_right_) return false;
                if (!visited_r[r]) {
                    visited_r[r] = 1u;
                    if (match_r[r] == -1) {
                        can_augment = true;
                        break;
                    }
                    const size_t lu = static_cast<size_t>(match_r[r]);
                    if (!reached_l[lu]) {
                        reached_l[lu] = 1u;
                        touched_l.push_back(lu);
                        bfs_q.push_back(lu);
                    }
                }
            }

            size_t head = 0;
            while (head < bfs_q.size() && !can_augment) {
                const size_t u = bfs_q[head++];
                for (size_t r : adj_[u]) {
                    if (!visited_r[r]) {
                        visited_r[r] = 1u;
                        if (match_r[r] == -1) {
                            can_augment = true;
                            break;
                        }
                        const size_t lu = static_cast<size_t>(match_r[r]);
                        if (!reached_l[lu]) {
                            reached_l[lu] = 1u;
                            touched_l.push_back(lu);
                            bfs_q.push_back(lu);
                        }
                    }
                }
            }

            if (can_augment) {
                out_x2.push_back(x);
            } else {
                std::sort(touched_l.begin(), touched_l.end());
                out_circuits[x] = touched_l;
            }
            for (size_t lu : touched_l) reached_l[lu] = 0u;
        }
        return true;
    }

private:
    bool augment_dfs(size_t lu, std::vector<uint8_t>& visited, std::vector<int>& match_r) const {
        for (size_t r : adj_[lu]) {
            if (r < n_right_ && !visited[r]) {
                visited[r] = 1u;
                if (match_r[r] == -1 || augment_dfs(static_cast<size_t>(match_r[r]), visited, match_r)) {
                    match_r[r] = static_cast<int>(lu);
                    return true;
                }
            }
        }
        return false;
    }

    std::vector<std::vector<size_t>> adj_;
    size_t n_right_ = 0;
};

// Exact Graphic Matroid: edges (u, v) on n_verts vertices; independent iff acyclic.
class GraphicMatroid {
public:
    GraphicMatroid(std::vector<std::pair<size_t, size_t>> edges, size_t n_verts)
        : edges_(std::move(edges)), n_verts_(n_verts) {}

    bool is_independent(const std::vector<size_t>& subset) const {
        std::vector<size_t> parent(n_verts_);
        std::iota(parent.begin(), parent.end(), 0u);
        auto find_root = [&](size_t a) {
            while (parent[a] != a) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        for (size_t e : subset) {
            if (e >= edges_.size()) return false;
            const auto [u, v] = edges_[e];
            if (u >= n_verts_ || v >= n_verts_) return false;
            const size_t ru = find_root(u);
            const size_t rv = find_root(v);
            if (ru == rv) return false;
            parent[ru] = rv;
        }
        return true;
    }

    bool exchange_info(const std::vector<size_t>& subset,
                       const std::vector<size_t>& candidates,
                       std::vector<size_t>& out_x2,
                       std::vector<std::vector<size_t>>& out_circuits) const {
        out_x2.clear();
        out_circuits.assign(edges_.size(), {});
        if (!is_independent(subset)) return false;

        std::vector<std::vector<std::pair<size_t, size_t>>> adj(n_verts_);
        for (size_t e : subset) {
            const auto [u, v] = edges_[e];
            adj[u].push_back({v, e});
            adj[v].push_back({u, e});
        }

        std::vector<int> prev_v(n_verts_, -1);
        std::vector<int> prev_e(n_verts_, -1);
        std::vector<uint8_t> seen(n_verts_, 0u);
        std::vector<size_t> bfs_q;
        bfs_q.reserve(n_verts_);

        for (size_t x : candidates) {
            if (x >= edges_.size()) return false;
            const auto [su, sv] = edges_[x];
            if (su >= n_verts_ || sv >= n_verts_) return false;
            if (su == sv) {
                out_circuits[x].clear();  // self-loop
                continue;
            }
            std::fill(seen.begin(), seen.end(), 0u);
            bfs_q.clear();
            seen[su] = 1u;
            prev_v[su] = -1;
            prev_e[su] = -1;
            bfs_q.push_back(su);

            bool found = false;
            size_t head = 0;
            while (head < bfs_q.size() && !found) {
                const size_t cur = bfs_q[head++];
                if (cur == sv) {
                    found = true;
                    break;
                }
                for (const auto [nxt, eid] : adj[cur]) {
                    if (!seen[nxt]) {
                        seen[nxt] = 1u;
                        prev_v[nxt] = static_cast<int>(cur);
                        prev_e[nxt] = static_cast<int>(eid);
                        bfs_q.push_back(nxt);
                    }
                }
            }
            if (!found) {
                out_x2.push_back(x);
            } else {
                std::vector<size_t> path_edges;
                size_t node = sv;
                while (node != su) {
                    path_edges.push_back(static_cast<size_t>(prev_e[node]));
                    node = static_cast<size_t>(prev_v[node]);
                }
                std::sort(path_edges.begin(), path_edges.end());
                out_circuits[x] = std::move(path_edges);
            }
        }
        return true;
    }

private:
    std::vector<std::pair<size_t, size_t>> edges_;
    size_t n_verts_ = 0;
};

struct MatroidIntersectionResult {
    bool ok = false;
    bool valid_m1 = false;
    bool valid_m2 = false;
    std::vector<size_t> selected;
    double weight = 0.0;
    std::vector<std::pair<size_t, double>> history;
    size_t iterations = 0;
};

// Exact Edmonds / Frank (1981) weighted matroid-intersection algorithm.
// Lexicographic (min cost, min hops) SPFA exchange-graph augmenting paths.
template <typename M2Type>
inline MatroidIntersectionResult edmonds_weighted_matroid_intersection(
    size_t n_elem,
    const std::vector<double>& weights,
    const PartitionMatroid& m1,
    const M2Type& m2) {
    MatroidIntersectionResult res{};
    if (weights.size() != n_elem) return res;
    for (double w : weights) {
        if (!std::isfinite(w)) return res;
    }

    constexpr double kInf = 1e30;
    constexpr double kTieEps = 1e-12;
    constexpr int kHopInf = std::numeric_limits<int>::max() / 4;

    std::vector<size_t> cur_s;
    cur_s.reserve(n_elem);
    std::vector<uint8_t> in_s(n_elem, 0u);
    std::vector<size_t> best_s;
    double best_weight = 0.0;
    res.history.push_back({0u, 0.0});

    std::vector<size_t> cands;
    std::vector<size_t> x1;
    std::vector<size_t> x2;
    std::vector<std::vector<size_t>> m2_circuits;
    std::vector<size_t> m1_circuit;
    std::vector<std::vector<size_t>> adj(n_elem);
    std::vector<double> v_cost(n_elem, 0.0);
    std::vector<double> dist_cost(n_elem, kInf);
    std::vector<int> dist_hops(n_elem, kHopInf);
    std::vector<int> prev(n_elem, -1);
    std::vector<uint8_t> in_q(n_elem, 0u);
    std::queue<size_t> q;

    for (size_t step = 0; step <= n_elem; ++step) {
        cands.clear();
        for (size_t i = 0; i < n_elem; ++i) {
            if (!in_s[i]) cands.push_back(i);
        }
        if (cands.empty()) break;

        x1.clear();
        for (size_t i = 0; i < n_elem; ++i) adj[i].clear();

        for (size_t x : cands) {
            if (m1.can_add(cur_s, x)) {
                x1.push_back(x);
            } else {
                m1.fundamental_circuit_members(cur_s, x, m1_circuit);
                for (size_t y : m1_circuit) adj[y].push_back(x);
            }
        }

        if (!m2.exchange_info(cur_s, cands, x2, m2_circuits)) return res;
        if (x1.empty() || x2.empty()) break;

        for (size_t x : cands) {
            for (size_t y : m2_circuits[x]) adj[x].push_back(y);
        }

        for (size_t i = 0; i < n_elem; ++i) {
            v_cost[i] = in_s[i] ? weights[i] : -weights[i];
            dist_cost[i] = kInf;
            dist_hops[i] = kHopInf;
            prev[i] = -1;
            in_q[i] = 0u;
        }

        while (!q.empty()) q.pop();
        for (size_t x : x1) {
            dist_cost[x] = v_cost[x];
            dist_hops[x] = 0;
            q.push(x);
            in_q[x] = 1u;
        }

        const size_t relax_limit = n_elem * n_elem + 5u;
        size_t relax_cnt = 0;
        while (!q.empty() && relax_cnt < relax_limit) {
            const size_t u = q.front();
            q.pop();
            in_q[u] = 0u;
            const double cu = dist_cost[u];
            const int hu = dist_hops[u];
            for (size_t v : adj[u]) {
                const double nc = cu + v_cost[v];
                const int nh = hu + 1;
                if ((nc < dist_cost[v] - kTieEps) ||
                    (std::abs(nc - dist_cost[v]) <= kTieEps && nh < dist_hops[v])) {
                    dist_cost[v] = nc;
                    dist_hops[v] = nh;
                    prev[v] = static_cast<int>(u);
                    ++relax_cnt;
                    if (!in_q[v]) {
                        q.push(v);
                        in_q[v] = 1u;
                    }
                }
            }
        }

        int best_end = -1;
        double best_end_cost = kInf;
        int best_end_hops = kHopInf;
        for (size_t x : x2) {
            if (dist_hops[x] < kHopInf) {
                if ((dist_cost[x] < best_end_cost - kTieEps) ||
                    (std::abs(dist_cost[x] - best_end_cost) <= kTieEps &&
                     dist_hops[x] < best_end_hops)) {
                    best_end = static_cast<int>(x);
                    best_end_cost = dist_cost[x];
                    best_end_hops = dist_hops[x];
                }
            }
        }

        if (best_end == -1) break;

        int cur = best_end;
        while (cur != -1) {
            in_s[static_cast<size_t>(cur)] = static_cast<uint8_t>(!in_s[static_cast<size_t>(cur)]);
            cur = prev[static_cast<size_t>(cur)];
        }
        cur_s.clear();
        double cur_w = 0.0;
        for (size_t i = 0; i < n_elem; ++i) {
            if (in_s[i]) {
                cur_s.push_back(i);
                cur_w += weights[i];
            }
        }
        ++res.iterations;
        res.history.push_back({cur_s.size(), cur_w});
        if (cur_w > best_weight + kTieEps) {
            best_weight = cur_w;
            best_s = cur_s;
        }
    }

    res.selected = std::move(best_s);
    res.weight = best_weight;
    res.valid_m1 = m1.is_independent(res.selected);
    res.valid_m2 = m2.is_independent(res.selected);
    res.ok = res.valid_m1 && res.valid_m2;
    return res;
}

template <typename M2Type>
inline MatroidIntersectionResult greedy_matroid_intersection(
    size_t n_elem,
    const std::vector<double>& weights,
    const PartitionMatroid& m1,
    const M2Type& m2) {
    MatroidIntersectionResult res{};
    if (weights.size() != n_elem) return res;
    std::vector<size_t> order(n_elem);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (weights[a] != weights[b]) return weights[a] > weights[b];
        return a < b;
    });
    std::vector<size_t> sel;
    std::vector<size_t> cand;
    double total = 0.0;
    for (size_t e : order) {
        if (!std::isfinite(weights[e]) || weights[e] <= 0.0) continue;
        cand = sel;
        cand.push_back(e);
        if (m1.is_independent(cand) && m2.is_independent(cand)) {
            sel.push_back(e);
            total += weights[e];
        }
    }
    std::sort(sel.begin(), sel.end());
    res.selected = std::move(sel);
    res.weight = total;
    res.valid_m1 = m1.is_independent(res.selected);
    res.valid_m2 = m2.is_independent(res.selected);
    res.ok = res.valid_m1 && res.valid_m2;
    return res;
}

// Exact pruned exponential oracle over all 2^n subsets (for verification).
template <typename M2Type>
inline MatroidIntersectionResult brute_force_matroid_intersection(
    size_t n_elem,
    const std::vector<double>& weights,
    const PartitionMatroid& m1,
    const M2Type& m2) {
    MatroidIntersectionResult res{};
    if (weights.size() != n_elem || n_elem > 24u) return res;

    std::vector<double> suffix_pos(n_elem + 1u, 0.0);
    for (size_t i = n_elem; i > 0; --i) {
        suffix_pos[i - 1u] = suffix_pos[i] + (weights[i - 1u] > 0.0 ? weights[i - 1u] : 0.0);
    }

    std::vector<size_t> cur;
    cur.reserve(n_elem);
    std::vector<size_t> best_s;
    double best_w = 0.0;

    auto dfs = [&](auto& self, size_t idx, double cur_w) -> void {
        if (cur_w > best_w + 1e-12) {
            best_w = cur_w;
            best_s = cur;
        }
        if (idx == n_elem) return;
        if (cur_w + suffix_pos[idx] <= best_w + 1e-12) return;
        if (weights[idx] > 0.0) {
            cur.push_back(idx);
            if (m1.is_independent(cur) && m2.is_independent(cur)) {
                self(self, idx + 1u, cur_w + weights[idx]);
            }
            cur.pop_back();
        }
        self(self, idx + 1u, cur_w);
    };

    dfs(dfs, 0u, 0.0);
    std::sort(best_s.begin(), best_s.end());
    res.selected = std::move(best_s);
    res.weight = best_w;
    res.valid_m1 = m1.is_independent(res.selected);
    res.valid_m2 = m2.is_independent(res.selected);
    res.ok = res.valid_m1 && res.valid_m2;
    return res;
}

// =============================================================================
// Pillar 3 — V23-B2: Exact Continuous Lovasz-Extension Submodular B=4 Cache
//                    Selector & Projected-Subgradient SFM
// =============================================================================

struct LovaszResult {
    double value = 0.0;
    std::vector<double> subgrad;
    std::vector<size_t> order;
    std::vector<std::pair<double, std::vector<size_t>>> superlevels;
};

// Exact Continuous Lovasz Extension f_L(x) and subgradient g in partial f_L(x):
//   Sort pi so x[pi[0]] >= x[pi[1]] >= ... >= x[pi[n-1]].
//   f_L(x) = f(empty) + sum_{k=0..n-1} x[pi[k]] * (f(S_{k+1}) - f(S_k)),
//   g[pi[k]] = f(S_{k+1}) - f(S_k).
template <typename SetFn>
inline LovaszResult lovasz_extension_and_subgrad(const SetFn& f_oracle,
                                                 const std::vector<double>& x,
                                                 bool collect_superlevels = true) {
    const size_t n = x.size();
    LovaszResult res{};
    res.order.resize(n);
    std::iota(res.order.begin(), res.order.end(), 0u);
    std::sort(res.order.begin(), res.order.end(), [&](size_t a, size_t b) {
        if (x[a] != x[b]) return x[a] > x[b];
        return a < b;
    });

    std::vector<size_t> s;
    s.reserve(n);
    double f_prev = f_oracle(s);
    double val = f_prev;
    res.subgrad.assign(n, 0.0);
    if (collect_superlevels) {
        res.superlevels.reserve(n + 1u);
        res.superlevels.push_back({f_prev, s});
    }

    for (size_t idx : res.order) {
        s.push_back(idx);
        const double f_cur = f_oracle(s);
        const double delta = f_cur - f_prev;
        val += x[idx] * delta;
        res.subgrad[idx] = delta;
        if (collect_superlevels) {
            res.superlevels.push_back({f_cur, s});
        }
        f_prev = f_cur;
    }
    res.value = val;
    return res;
}

// Monotone submodular B=4 weighted diminishing-returns coverage:
//   f_cov(S) = sum_u w_u * (1 - exp(-sum_{e in S} a_{e,u})).
class WeightedCoverageSubmodular {
public:
    WeightedCoverageSubmodular(size_t n_items,
                               std::vector<double> demand_w,
                               std::vector<double> bundle_cov_flat)
        : n_items_(n_items),
          n_demands_(demand_w.size()),
          demand_w_(std::move(demand_w)),
          bundle_cov_(std::move(bundle_cov_flat)) {}

    double operator()(const std::vector<size_t>& s) const noexcept {
        if (s.empty() || n_demands_ == 0) return 0.0;
        double total = 0.0;
        for (size_t u = 0; u < n_demands_; ++u) {
            double acc = 0.0;
            for (size_t e : s) {
                if (e < n_items_) {
                    acc += bundle_cov_[e * n_demands_ + u];
                }
            }
            if (acc > 0.0) {
                total += demand_w_[u] * (1.0 - std::exp(-acc));
            }
        }
        return total;
    }

    size_t n_items() const noexcept { return n_items_; }
    size_t n_demands() const noexcept { return n_demands_; }

private:
    size_t n_items_ = 0;
    size_t n_demands_ = 0;
    std::vector<double> demand_w_;
    std::vector<double> bundle_cov_;  // row-major [n_items][n_demands]
};

struct SubsetOptResult {
    std::vector<size_t> selected;
    double value = 0.0;
};

// Nemhauser-Wolsey-Fisher (1 - 1/e) greedy cardinality-constrained maximizer.
template <typename SetFn>
inline SubsetOptResult submodular_greedy_topk(const SetFn& f_oracle, size_t n, size_t k) {
    SubsetOptResult res{};
    if (k > n) k = n;
    std::vector<uint8_t> chosen(n, 0u);
    std::vector<size_t> s;
    s.reserve(k);
    double cur_f = f_oracle(s);
    for (size_t step = 0; step < k; ++step) {
        size_t best_e = n;
        double best_gain = -1e300;
        for (size_t e = 0; e < n; ++e) {
            if (chosen[e]) continue;
            s.push_back(e);
            const double gain = f_oracle(s) - cur_f;
            s.pop_back();
            if (gain > best_gain) {
                best_gain = gain;
                best_e = e;
            }
        }
        if (best_e == n) break;
        chosen[best_e] = 1u;
        s.push_back(best_e);
        cur_f += best_gain;
    }
    res.selected = std::move(s);
    res.value = cur_f;
    return res;
}

// Naive modular Top-K baseline ranking items solely by singleton f({e}).
template <typename SetFn>
inline SubsetOptResult modular_naive_topk(const SetFn& f_oracle, size_t n, size_t k) {
    SubsetOptResult res{};
    if (k > n) k = n;
    std::vector<std::pair<double, size_t>> solo;
    solo.reserve(n);
    std::vector<size_t> one(1u, 0u);
    for (size_t e = 0; e < n; ++e) {
        one[0] = e;
        solo.push_back({f_oracle(one), e});
    }
    std::sort(solo.begin(), solo.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    res.selected.reserve(k);
    for (size_t i = 0; i < k; ++i) res.selected.push_back(solo[i].second);
    res.value = f_oracle(res.selected);
    return res;
}

struct SfmResult {
    double best_val = 0.0;
    std::vector<size_t> best_set;
    double cont_min = 0.0;
    size_t iterations = 0;
};

// Submodular Function Minimization (SFM) via projected subgradient descent on
// the convex Lovasz extension h_L(x) over [0, 1]^n with exact superlevel rounding.
template <typename SetFn>
inline SfmResult exact_sfm_lovasz_subgrad(const SetFn& h_oracle,
                                          size_t n,
                                          size_t max_iters = 600u,
                                          double step_scale = 1.5) {
    SfmResult res{};
    std::vector<double> x(n, 0.5);
    double best_val = 1e300;
    double cont_min = 1e300;
    std::vector<size_t> best_set;

    for (size_t it = 1; it <= max_iters; ++it) {
        const LovaszResult lv = lovasz_extension_and_subgrad(h_oracle, x, true);
        if (lv.value < cont_min) cont_min = lv.value;
        for (const auto& [sv, sset] : lv.superlevels) {
            if (sv < best_val - 1e-12) {
                best_val = sv;
                best_set = sset;
            }
        }
        double gnorm_sq = 0.0;
        for (double gi : lv.subgrad) gnorm_sq += gi * gi;
        const double gnorm = std::sqrt(gnorm_sq);
        res.iterations = it;
        if (gnorm <= 1e-12) break;
        const double step = (step_scale / std::sqrt(static_cast<double>(it))) / gnorm;
        for (size_t i = 0; i < n; ++i) {
            const double nx = x[i] - step * lv.subgrad[i];
            x[i] = (nx < 0.0) ? 0.0 : ((nx > 1.0) ? 1.0 : nx);
        }
    }

    std::sort(best_set.begin(), best_set.end());
    res.best_val = best_val;
    res.best_set = std::move(best_set);
    res.cont_min = cont_min;
    return res;
}

}  // namespace w148d
}  // namespace nemochonk
}  // namespace hf
