#include "nemochonk_w138_a_mtp_v4_occupancy.hpp"
#include "settings_registry.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <set>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w138a {
static float legacy_half(uint16_t h) {
    unsigned m = h & 1023, e = (h >> 10) & 31;
    const unsigned sign = unsigned(h & 32768) << 16;
    if (!e && !m) return std::bit_cast<float>(sign);
    if (!e) {
        e = 113;
        while (m < 1024) { m *= 2; --e; }
        m -= 1024;
    } else e = e == 31 ? 255 : e + 112;
    return std::bit_cast<float>(sign | (e << 23) | (m << 13));
}

static bool same(float x, float y) {
    return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
}

static float legacy_inv(const float* row) {
    float s[256]{}, partial[32]{};
    for (int i = 0; i < 3072; i += 4) {
        const float* x = row + i;
        float& v = s[(i / 4) % 256];
        v = std::fma(x[0], x[0], std::fma(x[1], x[1], std::fma(x[2], x[2], std::fma(x[3], x[3], v))));
    }
    auto shuffle = [](float* x) {
        for (int offset : {16, 8, 4, 2, 1})
            for (int lane = 0; lane + offset < 32; ++lane) x[lane] += x[lane+offset];
        return x[0];
    };
    for (int i = 0; i < 8; ++i) partial[i] = shuffle(s + 32*i);
    return 1.0f / std::sqrt(shuffle(partial) / 3072.0f + 1e-5f);
}

static void parity() {
    for (unsigned h = 0; h < 65536; ++h) {
        assert(same(unpack(h, false), legacy_half(h)));
        assert(same(unpack(h, true), std::bit_cast<float>(h << 16)));
    }
    std::mt19937 rng(138);
    constexpr int H = 3072;
    constexpr int slots[] = {2, 0, -1, 1};
    constexpr int tokens[] = {-1, 2, 4, 1};
    constexpr uint32_t edges[] = {0, 0x80000000, 1, 0x80000001, 0x7fc01234, 0x7f800000};
    for (uint32_t bits : edges) {
        std::array<float,H> row{};
        row.fill(std::bit_cast<float>(bits));
        assert(same(legacy_inv(row.data()), inverse_rms(row.data(), 1e-5f)));
    }
    for (int m = 1; m <= 16; ++m) {
        for (int batch = 1; batch <= 4; ++batch) {
            assert(draft(true, batch, 2, m, H) == (batch == 4 && m == 4));
            const int32_t offsets[] = {0, 2, 4, batch == 4 ? 6 : 0, 0};
            assert(micro(true, offsets, m, true, false, true)
                   == (batch == 4 && m >= 9 && m <= 12));
        }
        for (int type = 0; type < 3; ++type) {
            std::vector<float> table(4*H), hidden(4*H, -1), expected(hidden), mixed(4*H);
            std::vector<uint16_t> raw(4*H);
            for (int i = 0; i < 4*H; ++i) {
                raw[i] = rng();
                table[i] = type == 1 ? std::bit_cast<float>(uint32_t(rng())) :
                    type == 0 ? std::bit_cast<float>(unsigned(raw[i]) << 16) : legacy_half(raw[i]);
            }
            for (int r = 0; r < 4; ++r) {
                if (slots[r] >= 0) std::memcpy(&expected[r*H], &table[slots[r]*H], H*sizeof(float));
                for (int block = 0; block < 24; ++block)
                    for (int t = 0; t < 128; ++t) {
                        const int d = block*128+t, i = r*H+d;
                        const size_t src = embedding_index(tokens[r], 4, d);
                        mixed[i] = type == 1 ? table[src] : unpack(raw[src], type == 0);
                        if (slots[r] >= 0) hidden[i] = table[slots[r]*H+d];
                    }
                assert(!std::memcmp(&mixed[r*H], &table[(r == 1 ? 2 : r == 3 ? 1 : 0)*H], H*sizeof(float)));
            }
            assert(!std::memcmp(expected.data(), hidden.data(), hidden.size()*sizeof(float)));
        }
        for (bool routed : {false,true}) {
            std::vector<float> pool(4*H, -1), reference(pool);
            for (int r = 0; r < m; ++r) {
                std::array<float,H> legacy{}, fused{}, w{};
                auto sample = [&] { return std::uniform_real_distribution<float>(-5,5)(rng); };
                for (int i = 0; i < H; ++i) {
                    const float res = r < 6 && i == 17 ? std::bit_cast<float>(edges[r]) : sample();
                    const float a = sample(), b = sample();
                    w[i] = sample();
                    float update = a;
                    if (routed) update += b;
                    legacy[i] = res;
                    legacy[i] += update;
                    fused[i] = res + (routed ? a + b : a);
                    assert(same(legacy[i], fused[i]));
                }
                const float inv = inverse_rms(fused.data(), 1e-5f);
                const float ref = legacy_inv(legacy.data());
                assert(same(inv, ref));
                const int slot = slots[r%4];
                for (int i = 0; i < H; ++i) {
                    legacy[i] *= ref;
                    legacy[i] *= w[i];
                    fused[i] = fused[i] * inv * w[i];
                    assert(same(legacy[i], fused[i]));
                    if (slot >= 0) pool[slot*H+i] = fused[i];
                }
                if (slot >= 0) std::memcpy(&reference[slot*H], legacy.data(), H*sizeof(float));
            }
            assert(!std::memcmp(reference.data(), pool.data(), pool.size()*sizeof(float)));
        }
    }
}

int run() {
    std::set<std::string_view> names;
    for (const auto& spec : hf::settings::registry()) {
        assert(names.insert(spec.name).second);
        if (spec.name == std::string_view(key)) {
            assert(spec.type == hf::settings::Type::Bool && !spec.reserved);
            assert(std::string_view(spec.default_value) == "0");
        }
    }
    assert(names.contains(key));
    assert(!draft(false,4,2,4,3072) && !draft(true,4,3,4,3072) && !draft(true,4,2,4,3071));
    int32_t offsets[] = {0,3,6,9,0};
    assert(!micro(false,offsets,12,true,false,true) && !micro(true,nullptr,12,true,false,true));
    assert(!micro(true,offsets,12,true,true,true) && !micro(true,offsets,12,true,false,false));
    assert(!micro(true,offsets,12,false,false,true) && !micro(true,offsets,9,true,false,true));
    offsets[4] = 10;
    assert(!micro(true,offsets,12,true,false,true));
    parity();
    record(1,52,96);
    record(1,52,4);
    record(2,100,4);
    assert(dispatches == 3 && launches_saved == 4 && ctas_before == 204 && ctas_after == 104);
    std::printf("PASS registry=%zu duplicates=0 gates and counters, B1..4 M1..16, BF16/FP16 exhaustive, FP32 inputs, residual/RMS/scatter bit mismatches=0\n", names.size());
    return 0;
}
} // namespace hf::nemochonk::w138a

int main() { return hf::nemochonk::w138a::run(); }
