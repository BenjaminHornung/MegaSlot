// Native-Linux pack / L: CPU test of include/lora_rows.cuh.
//   1. projection, stage 1 and stage 2 in random order give the same bytes as the three old kernels one after the other: BF16 with one
//      to three slots, INT8 with and without group scales, plain add and relu2 + WHT, phase gates, odd ranks, unaligned weights
//   2. a workgroup only reports what it has completely stored, every block is finished exactly once and reported to the residual
//      update behind it, all counters are zero afterwards
//   3. the copy of the old kernels in old_lora_kernels.hpp still matches the engine (needs the source path as argument)
#include "cpu_lanes.hpp"

struct __nv_bfloat16 { uint16_t bits; };
struct __nv_bfloat162 { uint16_t x, y; };
static inline float __bfloat162float(__nv_bfloat16 v) { return __uint_as_float(uint32_t(v.bits) << 16); }
static inline float2 __bfloat1622float2(__nv_bfloat162 v) { return {__uint_as_float(uint32_t(v.x) << 16), __uint_as_float(uint32_t(v.y) << 16)}; }
static inline int __clz(unsigned v) { return v ? __builtin_clz(v) : 32; }
template <typename T> static inline T __ldg(const T* p) { return *p; }

#include "old_lora_kernels.hpp"
#include "lora_rows.cuh"

#include <fstream>
#include <random>
#include <sstream>
#include <string>

using namespace hf;
static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static_assert(sizeof(old_lora::RuntimeLoRASlotDesc) == sizeof(LoraSlotBf16) && sizeof(old_lora::RuntimeLoRAInt8SlotDesc) == sizeof(LoraSlotInt8));

using Rng = std::mt19937;
static int pick(Rng& g, std::initializer_list<int> v) { return *(v.begin() + g() % v.size()); }

// Buffer whose start is `mis` bytes away from a 64-byte boundary.
template <typename T>
struct Buf {
    std::vector<unsigned char> raw;
    size_t n = 0, off = 0;
    Buf() = default;
    explicit Buf(size_t count, size_t mis = 0) : raw(count * sizeof(T) + 128 + mis), n(count) {
        off = (64 - reinterpret_cast<uintptr_t>(raw.data()) % 64) % 64 + mis;
    }
    Buf(const Buf& o) : Buf(o.n, 0) { if (n) std::memcpy(data(), o.data(), n * sizeof(T)); }
    Buf& operator=(Buf o) { raw.swap(o.raw); n = o.n; off = o.off; return *this; }
    Buf(Buf&& o) noexcept : raw(std::move(o.raw)), n(o.n), off(o.off) {}
    T* data() const { return reinterpret_cast<T*>(const_cast<unsigned char*>(raw.data()) + off); }
    T& operator[](size_t i) const { return data()[i]; }
    bool same(const Buf& o) const { return n == o.n && (n == 0 || !std::memcmp(data(), o.data(), n * sizeof(T))); }
};

struct Adapter { // one slot, BF16 or INT8
    Buf<__nv_bfloat16> a, b;
    Buf<int8_t> a8, b8;
    Buf<float> as, bs, ag, bg;
};
struct Setup {
    int kind = 0, M = 1, in = 0, out = 0, stride = 0, slot = 0;
    float clamp = 0.0f;
    Buf<float> x, y;
    Buf<uint16_t> suh;
    Buf<uint8_t> phase;
    bool has_phase = false;
    Adapter ad[3];
    std::vector<old_lora::RuntimeLoRASlotDesc> t16[3];
    std::vector<old_lora::RuntimeLoRAInt8SlotDesc> t8;
    const old_lora::RuntimeLoRASlotDesc* t2 = nullptr; // slot 2 is reached through a pointer
    bool present[3] = {};
    std::string text() const {
        std::ostringstream s;
        s << "kind " << kind << " M " << M << " in " << in << " out " << out << " stride " << stride << " slots " << present[0] << present[1] << present[2]
          << " phase " << has_phase << " clamp " << clamp;
        if (kind & LoraTail::Int8) s << " rank " << t8[size_t(slot)].rank << " groups " << t8[size_t(slot)].a_group << "/" << t8[size_t(slot)].b_group;
        else for (int i = 0; i < 3; ++i) if (present[i]) s << " rank" << i << " " << t16[i][size_t(slot)].rank;
        return s.str();
    }
};

static void make(Setup& c, Rng& g, bool big) {
    std::normal_distribution<float> N(0.f, 1.f);
    c.kind = pick(g, {0, 0, LoraTail::Relu2Wht, LoraTail::Relu2Wht | LoraTail::KeepAct, LoraTail::Int8, LoraTail::Int8 | LoraTail::Relu2Wht | LoraTail::KeepAct});
    const bool i8 = (c.kind & LoraTail::Int8) != 0;
    c.M = pick(g, {1, 1, 2, 3, 4, 4, 5, 6, 8});
    c.in = big ? 3072 : pick(g, {128, 192, 768, 1000, 1002, 1536});
    c.out = big ? 3072 : pick(g, {128, 256, 384});
    c.stride = pick(g, {1, 4, 7, 16, 17, 32, 40, 64});
    if (!i8 && c.M == 1 && (big || (g() & 1))) c.kind |= LoraTail::Wide;
    c.slot = int(g() % 3);
    c.clamp = (g() % 3) ? 3.7f : 0.0f;
    c.x = Buf<float>(size_t(c.M) * c.in, (g() % 5 == 0) ? 4 : 0);
    for (size_t i = 0; i < c.x.n; ++i) c.x[i] = N(g);
    c.y = Buf<float>(size_t(c.M) * c.out);
    for (size_t i = 0; i < c.y.n; ++i) c.y[i] = N(g);
    c.suh = Buf<uint16_t>(size_t(c.out));
    for (size_t i = 0; i < c.suh.n; ++i) c.suh[i] = float_to_half(((g() & 1) ? 1.f : -1.f) * (0.5f + std::fabs(N(g))));
    c.has_phase = g() % 2 == 0;
    c.phase = Buf<uint8_t>(size_t(c.M));
    for (int m = 0; m < c.M; ++m) c.phase[size_t(m)] = uint8_t(g() % 3);
    const auto rank_of = [&]() { return std::min(c.stride, 1 + int(g() % 2 ? g() % 64 : unsigned(c.stride - 1))); };
    const auto gate = [&]() { return (g() % 2) ? 0u : uint32_t(1 + g() % 2); };
    if (i8) {
        c.present[0] = true;
        c.t8.assign(3, {});
        Adapter& A = c.ad[0];
        auto& d = c.t8[size_t(c.slot)];
        d.rank = rank_of();
        A.a8 = Buf<int8_t>(size_t(d.rank) * c.in, g() % 5 == 0 ? 2 : 0);
        A.b8 = Buf<int8_t>(size_t(d.rank) * c.out);
        for (size_t i = 0; i < A.a8.n; ++i) A.a8[i] = int8_t(int(g() % 255) - 127);
        for (size_t i = 0; i < A.b8.n; ++i) A.b8[i] = int8_t(int(g() % 255) - 127);
        A.as = Buf<float>(size_t(d.rank)); A.bs = Buf<float>(size_t(d.rank));
        for (int r = 0; r < d.rank; ++r) { A.as[size_t(r)] = 0.01f * std::fabs(N(g)); A.bs[size_t(r)] = 0.01f * N(g); }
        d.a_i8 = A.a8.data(); d.b_i8 = A.b8.data(); d.a_sc = A.as.data(); d.b_sc_eff = A.bs.data();
        d.in_dim = (g() & 1) ? c.in : 0; d.out_dim = (g() & 1) ? c.out : 0;
        d.phase_gate = gate();
        if (g() & 1) {
            d.a_group = pick(g, {128, 64, 96, 4});
            d.b_group = pick(g, {128, 32, 100, 6});
            A.ag = Buf<float>(size_t(d.rank) * size_t((c.in + d.a_group - 1) / d.a_group));
            A.bg = Buf<float>(size_t(d.rank) * size_t((c.out + d.b_group - 1) / d.b_group));
            for (size_t i = 0; i < A.ag.n; ++i) A.ag[i] = 0.01f * std::fabs(N(g));
            for (size_t i = 0; i < A.bg.n; ++i) A.bg[i] = 0.02f * std::fabs(N(g));
            d.a_gsc = A.ag.data(); d.b_gsc = A.bg.data();
        }
        return;
    }
    const int which = 1 + int(g() % 7);
    for (int s = 0; s < 3; ++s) {
        c.present[s] = (which >> s) & 1;
        if (!c.present[s]) continue;
        c.t16[s].assign(3, {});
        auto& d = c.t16[s][size_t(c.slot)];
        d.rank = g() % 9 == 0 ? 0 : rank_of(); // an empty row: this slot has no such target
        Adapter& A = c.ad[s];
        A.a = Buf<__nv_bfloat16>(size_t(d.rank) * c.in + 8, g() % 6 == 0 ? 2 : 0);
        A.b = Buf<__nv_bfloat16>(size_t(d.rank) * c.out + 8, g() % 6 == 0 ? 2 : 0);
        for (size_t i = 0; i < A.a.n; ++i) A.a[i].bits = uint16_t(__float_as_uint(0.05f * N(g)) >> 16);
        for (size_t i = 0; i < A.b.n; ++i) A.b[i].bits = uint16_t(__float_as_uint(0.05f * N(g)) >> 16);
        d.a = A.a.data(); d.b = A.b.data();
        d.scale = g() % 9 == 0 ? 0.0f : 0.25f + std::fabs(N(g));
        d.in_dim = (g() & 1) ? c.in : 0; d.out_dim = (g() & 1) ? c.out : 0;
        d.phase_gate = gate();
    }
    c.t2 = c.present[2] ? c.t16[2].data() : nullptr;
}

struct Result { Buf<float> y; Buf<uint16_t> rotated; std::vector<float> h; };
constexpr float kUnset = 1e30f;

static void old_kernels(const Setup& c, Result& r) {
    using namespace old_lora;
    std::vector<float>& h = r.h;
    h.assign(size_t(3) * c.M * c.stride, kUnset);
    const uint8_t* phase = c.has_phase ? c.phase.data() : nullptr;
    const auto grid = [](int nx, int ny, int threads, auto&& fn) {
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) lanes::run(threads, {x, y, 0}, fn);
    };
    if (c.kind & LoraTail::Int8) {
        grid(c.M, c.stride, 256, [&] { runtime_lora_i8_stage1_kernel(c.t8.data(), c.slot, c.x.data(), h.data(), c.M, c.in, c.stride, phase); });
        if (c.kind & LoraTail::Relu2Wht)
            grid(c.out / 128, 1, 256, [&] { runtime_lora_i8_stage2_relu2_wht128_kernel(c.t8.data(), c.slot, h.data(), r.y.data(), c.suh.data(), r.rotated.data(), c.M, c.out, c.stride, c.clamp, phase); });
        else
            grid((c.out + 255) / 256, c.M, 256, [&] { runtime_lora_i8_stage2_kernel<64>(c.t8.data(), c.slot, h.data(), r.y.data(), c.M, c.out, c.stride, 0, phase); });
        return;
    }
    const RuntimeLoRASlotDesc *t0 = c.present[0] ? c.t16[0].data() : nullptr, *t1 = c.present[1] ? c.t16[1].data() : nullptr;
    const RuntimeLoRASlotDesc* const* t2 = c.present[2] || (c.M & 1) ? &c.t2 : nullptr;
    if (c.kind & LoraTail::Wide)
        grid(1, c.stride, 256, [&] { runtime_lora_3slot_stage1_mtiled_shfl_kernel<256, 1, true>(t0, t1, t2, c.slot, c.x.data(), h.data(), c.M, c.in, c.stride, phase, nullptr); });
    else if (c.M == 1)
        grid(1, c.stride, 128, [&] { runtime_lora_3slot_stage1_mtiled_shfl_kernel<128, 1, true>(t0, t1, t2, c.slot, c.x.data(), h.data(), c.M, c.in, c.stride, phase, nullptr); });
    else
        grid(1, c.stride, 128, [&] { runtime_lora_3slot_stage1_mtiled_shfl_kernel<128, 8, true>(t0, t1, t2, c.slot, c.x.data(), h.data(), c.M, c.in, c.stride, phase, nullptr); });
    if ((c.kind & LoraTail::Relu2Wht) == 0)
        grid(c.out / 64, 1, 64, [&] { runtime_lora_3slot_stage2_mtiled_bt_kernel<64, 64, false>(t0, t1, t2, c.slot, h.data(), r.y.data(), c.M, c.out, c.stride, 0, 0.0f, phase, nullptr); });
    else if (c.kind & LoraTail::KeepAct)
        grid(c.out / 128, c.M, 32, [&] { runtime_lora_3slot_stage2_decode_relu2_wht128_kernel<true, 64>(t0, t1, t2, c.slot, h.data(), r.y.data(), c.suh.data(), r.rotated.data(), c.M, c.out, c.stride, c.clamp, phase); });
    else
        grid(c.out / 128, c.M, 32, [&] { runtime_lora_3slot_stage2_decode_relu2_wht128_kernel<false, 64>(t0, t1, t2, c.slot, h.data(), r.y.data(), c.suh.data(), r.rotated.data(), c.M, c.out, c.stride, c.clamp, phase); });
}

static uint32_t g_counters[128], g_residual;
static float g_h[3 * 8 * 64];
static int g_updates;

// Workgroups of the projection and of stage 1 in random order. `late`: 0 random, 1 stage 1 last, 2 stage 1 first.
static void new_kernels(const Setup& c, const Result& old, Result& r, Rng& g, int late) {
    LoraTail t;
    t.arrivals = g_counters;
    t.groups_done = g_counters + kLoraTailMaxBlocks;
    if (c.kind & LoraTail::Int8) t.table[0] = c.t8.data();
    else {
        t.table[0] = c.present[0] ? c.t16[0].data() : nullptr;
        t.table[1] = c.present[1] ? c.t16[1].data() : nullptr;
        t.table[2] = c.present[2] || (c.M & 1) ? static_cast<const void*>(&c.t2) : nullptr;
    }
    t.x = c.x.data(); t.h = g_h; t.y = r.y.data(); t.phase = c.has_phase ? c.phase.data() : nullptr;
    if (c.kind & LoraTail::Relu2Wht) { t.w2_suh = c.suh.data(); t.rotated = r.rotated.data(); }
    t.clamp = c.clamp; t.slot = c.slot; t.M = c.M; t.in_dim = c.in; t.out_dim = c.out; t.stride = c.stride; t.kind = c.kind;
    t.groups = lora_stage1_groups(c.kind, c.stride);
    for (float& v : g_h) v = kUnset;
    const Buf<float> done = c.y;                     // what the projection will store
    for (size_t i = 0; i < r.y.n; ++i) r.y[i] = kUnset; // not computed yet
    const int blocks = c.out / 128;
    std::vector<int> order;
    for (int b = 0; b < blocks; ++b) order.push_back(b);
    for (int k = 0; k < t.groups; ++k) order.push_back(-1 - k);
    std::shuffle(order.begin(), order.end(), g);
    if (late) std::stable_partition(order.begin(), order.end(), [&](int i) { return (i >= 0) == (late == 1); });
    // The counter part of the residual update: how many blocks are final.
    WideResTail next;
    next.arrivals = &g_residual;
    next.total = blocks + 1; // never reached, so the update itself does not run here
    g_residual = 0;
    int now = 0; // the running workgroup
    const int per_group = (c.kind & LoraTail::Int8) ? kLoraTailRanksI8 : (c.kind & LoraTail::Wide) ? 1 : 2;
    lanes::on_atomic = [&](const uint32_t* p) {
        if (now >= 0 && p == t.arrivals + now) {
            bool stored = true;
            for (int m = 0; m < c.M; ++m)
                for (int k = 0; k < 128; ++k) stored = stored && r.y[size_t(m) * c.out + size_t(now * 128 + k)] == done[size_t(m) * c.out + size_t(now * 128 + k)];
            CHECK(stored, "the projection reports block %d before it is stored", now);
        } else if (p == t.groups_done) {
            bool stored = true;
            for (size_t s = 0; s < 3 * size_t(c.M); ++s)
                for (int k = (-1 - now) * per_group; k < std::min((-now) * per_group, c.stride); ++k) {
                    const size_t at = s * size_t(c.stride) + size_t(k);
                    stored = stored && (old.h[at] == kUnset || g_h[at] == old.h[at]);
                }
            CHECK(stored, "stage-1 workgroup %d reports before its results are stored", -1 - now);
        }
    };
    for (int i : order) {
        now = i;
        if (i >= 0)
            lanes::run(256, {i, 0, 0}, [&] {
                const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
                if (wave < c.M) std::memcpy(&r.y[size_t(wave) * c.out + size_t(i * 128 + lane * 4)], &done[size_t(wave) * c.out + size_t(i * 128 + lane * 4)], 16);
                if (!lora_rows::arrive_and_run(t, i)) return;
                wide_res_rows::arrive_and_run(next);
            });
        else
            lanes::run(256, {-1 - i, 0, 0}, [&] {
                const int group = -1 - i;
                if (c.kind & LoraTail::Int8) {
                    if (c.M == 1) lora_rows::stage1_int8<1, 3>(t, group);
                    else if (c.M <= 4) lora_rows::stage1_int8<4, 3>(t, group);
                    else lora_rows::stage1_int8<8, 1>(t, group);
                } else if (c.kind & LoraTail::Wide) lora_rows::stage1_bf16<true, 1, 4>(t, group);
                else if (c.M == 1) lora_rows::stage1_bf16<false, 1, 4>(t, group);
                else if (c.M <= 4) lora_rows::stage1_bf16<false, 4, 2>(t, group);
                else lora_rows::stage1_bf16<false, 8, 1>(t, group);
                lora_rows::finish_stage1(t, 0, next, 0);
            });
    }
    lanes::on_atomic = nullptr;
    g_updates = int(g_residual);
}

static void check_copy(const std::string& root) {
    if (root.empty()) { std::printf("copy check skipped (no source path)\n"); return; }
    const auto slurp = [](const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); };
    const std::string copy = slurp(root + "/tests/old_lora_kernels.hpp");
    int blocks = 0;
    for (size_t p = copy.find("\n//@ "); p != std::string::npos;) {
        const size_t eol = copy.find('\n', p + 1), next = copy.find("\n//@ ", eol);
        const std::string file = copy.substr(p + 5, eol - p - 5);
        if (file == "end") break;
        const std::string text = copy.substr(eol + 1, next - eol - 1);
        CHECK(text.size() > 40 && slurp(root + "/" + file).find(text) != std::string::npos, "the engine has changed this kernel, include/lora_rows.cuh must follow:\n%.120s", text.c_str());
        ++blocks;
        p = next;
    }
    CHECK(blocks == 19, "%d blocks in old_lora_kernels.hpp", blocks);
}

int main(int argc, char** argv) {
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 200;
    check_copy(argc > 1 ? argv[1] : "");
    Rng g(11);
    int seen[32] = {};
    for (int k = 0; k < rounds; ++k) {
        Setup c;
        make(c, g, k % 50 == 49);
        ++seen[c.kind & 31];
        Result want{c.y, Buf<uint16_t>(size_t(c.M) * c.out), {}}, got{c.y, Buf<uint16_t>(size_t(c.M) * c.out), {}};
        for (size_t i = 0; i < want.rotated.n; ++i) want.rotated[i] = got.rotated[i] = 0x5555;
        old_kernels(c, want);
        new_kernels(c, want, got, g, k % 3);
        const std::string what = c.text();
        CHECK(want.y.same(got.y), "y differs: %s", what.c_str());
        CHECK(want.rotated.same(got.rotated), "rotated input differs: %s", what.c_str());
        CHECK(g_updates == c.out / 128, "%d of %d blocks reported to the residual update: %s", g_updates, c.out / 128, what.c_str());
        bool zero = true;
        for (uint32_t v : g_counters) zero = zero && v == 0;
        CHECK(zero, "a counter is not zero after use: %s", what.c_str());
        g_residual = 0;
    }
    std::printf("%s: %d checks, %d failures (add %d, relu2 %d, INT8 add %d, INT8 relu2 %d cases)\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail,
                seen[0] + seen[8], seen[2] + seen[6] + seen[10] + seen[14], seen[1], seen[7]);
    return g_fail != 0;
}
