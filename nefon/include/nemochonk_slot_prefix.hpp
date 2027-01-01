#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "prefix_hash.hpp"

namespace hf::nemochonk::slot_prefix {
inline constexpr int block = 256;

struct Scope {
    int& depth;
    explicit Scope(int& d) noexcept : depth(d) { ++depth; }
    ~Scope() { --depth; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline int boundary(int end) noexcept { return end - end % block; }

template<class Chain>
std::vector<Hash128> hashes(Hash128 seed, const int64_t* ids, int end, Chain chain) {
    std::vector<Hash128> out;
    out.reserve(end / block);
    for (int i = 0; i < boundary(end); i += block)
        out.push_back(seed = chain(seed, ids + i, block));
    return out;
}

// Same layer-major wire order as solo, independent of the current tier's stride.
template<class Copy>
void plane(int slot, int stride, int b, int layers, size_t layer_bytes, size_t row_bytes,
           size_t& cursor, size_t payload, Copy copy) {
    if (slot < 0 || b < 0 || b >= stride / block || !row_bytes)
        throw std::out_of_range("slot prefix block");
    const size_t row = size_t(slot) * stride + size_t(b) * block;
    const size_t bytes = block * row_bytes;
    if (row + block > layer_bytes / row_bytes)
        throw std::out_of_range("slot prefix layer");
    for (int i = 0; i < layers; ++i) {
        if (cursor > payload || payload - cursor < bytes)
            throw std::out_of_range("slot prefix payload");
        copy(size_t(i) * layer_bytes + row * row_bytes, cursor, bytes);
        cursor += bytes;
    }
}

template<class HasState>
int deepest(bool enabled, int end, int shared, HasState has_state) {
    if (enabled)
        for (int n = boundary(end); n > shared; n -= block)
            if (has_state(n / block - 1)) return n;
    return 0;
}
} // namespace hf::nemochonk::slot_prefix
