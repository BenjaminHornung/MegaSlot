// Engine-level KV coherence test on the fake HIP runtime.
// The KV store kernel is emulated: row p of layer l gets a stamp that depends on (l, tokens[0..p]).
// Whenever an attention kernel is about to read a KV buffer, every row [0, total) of that layer must carry the
// stamp of the CURRENT token history, no matter which copy (host, hot tier, VRAM mirror) it reads.
// The recurrent state is emulated the same way: each layer's slot holds (position, prefix hash), and every prefix
// snapshot must contain the state of exactly its own position.
// usage: coherence <model> <max_seq> <chunk> <seed> <rounds> <max_ctx>   (needs NEFON_STATETIER_INT8=0)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <regex>
#include <set>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>
#include "json.hpp"
#define private public
#include "nemochonk_engine.hpp"
#undef private
#include "fakehip.h"
using namespace hf::nemochonk;
static NemoChonkEngine* E;
static std::vector<int64_t> H;
static std::vector<uint64_t> P;  // history copy and prefix hashes
static long g_reads = 0, g_rows = 0, g_bad = 0, g_stores = 0, g_vram = 0, g_host = 0, g_other = 0, g_gather = 0;
static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}
static void sync_hist() {
    const auto& h = E->history_ids_;
    size_t i = 0, n = std::min(h.size(), H.size());
    if (n && h[n - 1] == H[n - 1] && h[n / 2] == H[n / 2] && std::memcmp(h.data(), H.data(), n * 8) == 0) i = n;
    else
        while (i < n && h[i] == H[i]) ++i;
    H.resize(h.size());
    P.resize(h.size());
    for (; i < h.size(); ++i) {
        H[i] = h[i];
        P[i] = mix((i ? P[i - 1] : 77) + uint64_t(h[i]) * 0x9E3779B97F4A7C15ULL);
    }
}
static uint64_t stamp(int l, int p) { return mix(P[size_t(p)] + uint64_t(l) * 1000003); }
static int layer_of(const uint8_t* kv, bool& vram) {
    vram = fh::is_dev(kv);
    for (int q = 0; q < E->cfg_.num_dsa_layers; ++q) {
        if (E->kv_mirror_.enabled() && kv == E->kv_mirror_.layer(q)) return q;
        if (E->d_dsa_kv_cache_ && kv == E->d_dsa_kv_cache_ + size_t(q) * E->dsa_kv_layer_bytes_) return q;
        if (E->d_dsa_kv_pageable_ && E->pageable_8m_runtime_active() &&
            kv == E->d_dsa_kv_pageable_ + size_t(q) * E->dsa_kv_layer_bytes_)
            return q;
    }
    return -1;
}
static long g_scribbles = 0;
// Rows a kernel stores into host memory: later kernels see them at once, the CPU only after it has waited for the GPU.
static std::unordered_map<uint8_t*, uint64_t> g_flight;
static void put_row(uint8_t* r, uint64_t s) {
    std::memcpy(r, &s, 8);
    std::memcpy(r + 232, &s, 8);
}
static void land_rows() {
    for (auto& [r, s] : g_flight) put_row(r, s);
    g_flight.clear();
}
static void before_copy(const void*, const void* src, size_t n) {
    const auto* lo = static_cast<const uint8_t*>(src);
    for (auto& [r, s] : g_flight)
        if (r >= lo && r < lo + n) { land_rows(); return; }
}
static bool row_is(const uint8_t* r, uint64_t s, bool gpu_view) {
    if (gpu_view && !g_flight.empty())
        if (auto it = g_flight.find(const_cast<uint8_t*>(r)); it != g_flight.end()) return it->second == s;
    uint64_t a, b;
    std::memcpy(&a, r, 8);
    std::memcpy(&b, r + 232, 8);
    return a == s && b == s;
}
static int g_bounce_pass[8] = {-1, -1, -1, -1, -1, -1, -1, -1}, g_bounce_next[8];
static long g_pool_checks = 0, g_native_stores = 0;
// ---- recurrent state: slot memory of each GDP layer carries (position, prefix hash); every update must continue
// exactly there ----
static long g_folds = 0, g_state_bad = 0, g_snaps = 0;
static int g_pass_lo = 0, g_last_layer = -1;
static uint64_t g_snap_digest = 0;
static int g_passes = 0, g_prev_layer = -1, g_prev_rows = 0;
struct St {
    int64_t pos;
    uint64_t h;
};
static uint64_t ph(int64_t pos) { return pos > 0 ? P[size_t(pos - 1)] : 0; }
static void bad(const char* what, int l, const St& s) {
    if (g_state_bad++ < 6)
        std::printf("STATE %s: layer %d at %lld, history %zu\n", what, l, (long long)s.pos, P.size());
}
static void fold(char* base, size_t layer_bytes, size_t stride_bytes, int M, bool hist, const char* what, bool ssm,
                 bool direct = false) {
    sync_hist();
    const char* b0 = reinterpret_cast<const char*>(ssm ? E->d_gdp_state_ : E->d_gdp_conv_state_);
    int cur = E->gdp_ring_slot_ % std::max(1, E->gdp_ring_slots_);
    const int slots = std::max(1, E->gdp_ring_slots_);
    if (direct) {
        const size_t slot = size_t(base - b0) / stride_bytes;
        if (int(slot) != cur) {
            std::printf("state pointer uses slot %zu, live is %d\n", slot, cur);
            ++g_state_bad;
        }
        base -= slot * stride_bytes;
    }
    const int l = int(size_t(base - b0) / layer_bytes);
    if (base < b0 || l >= 32) {
        std::printf("unknown state pointer\n");
        ++g_state_bad;
        return;
    }
    St s;
    std::memcpy(&s, base + size_t(cur) * stride_bytes, 16);
    ++g_folds;
    if (s.pos < 0 || size_t(s.pos) + size_t(M) > P.size() || s.h != ph(s.pos)) {
        bad(what, l, s);
        return;
    }
    if (ssm) {
        if (l == 0 && g_last_layer != 0) {
            g_pass_lo = int(s.pos);
            ++g_passes;
            g_prev_layer = -1;
        }
        g_last_layer = l;
    }
    for (int m = hist ? 1 : M; m <= M; ++m) {
        const St n{s.pos + m, ph(s.pos + m)};
        std::memcpy(base + size_t(hist ? (cur + m - 1) % slots : cur) * stride_bytes, &n, 16);
    }
}
static const float* g_base[7];
static long g_shifted = 0;
static void bases(const float* (&b)[7]) {
    const float* v[7] = {E->d_buf_qkv_,      E->d_buf_decay_,   E->d_buf_g_,    E->d_buf_beta_,
                         E->d_buf_beta_sig_, E->d_buf_gdp_out_, E->d_buf_zgate_};
    std::copy(v, v + 7, b);
}
static void check_rows(const char* qkv, int row_floats,
                       int M) {  // second half of a split chunk must read the rows after the first half
    const long d = (qkv - reinterpret_cast<const char*>(g_base[0])) / (4L * row_floats);
    const int l = g_last_layer;
    if (d == 0 && l == g_prev_layer && g_prev_rows != E->max_chunk_) {
        std::printf("STATE wrong rows: layer %d starts again at row 0 after %d rows\n", l, g_prev_rows);
        ++g_state_bad;
    }
    if (d != 0) {
        ++g_shifted;
        if (l != g_prev_layer || d != g_prev_rows) {
            std::printf("STATE wrong rows: layer %d reads from row %ld, expected %d\n", l, d, g_prev_rows);
            ++g_state_bad;
        }
    }
    g_prev_layer = l;
    g_prev_rows = d ? int(d) + M : M;
}
static size_t ssm_layer_bytes() {
    return size_t(E->cfg_.gdp_n_v_heads) * E->cfg_.gdp_v_head_dim * E->cfg_.gdp_qk_head_dim * 4;
}
static size_t conv_layer_bytes() { return E->gdp_conv_elems_ / 32 * 4; }
static bool state_kernel(const fh::Op& o) {
    auto p = [&](int i) { return reinterpret_cast<char*>(o.raw[size_t(i)]); };
    auto n = [&](int i) { return int(int32_t(o.raw[size_t(i)])); };
    const size_t sb = E->gdp_state_elems_ * 4, cb = E->gdp_conv_elems_ * 4;
    const auto has = [&](const char* s) { return o.name.find(s) != std::string::npos; };
    const int row = E->cfg_.gdp_n_qk_heads * E->cfg_.gdp_qk_head_dim * (1 + E->cfg_.gdp_num_householder) +
                    E->cfg_.gdp_n_v_heads * E->cfg_.gdp_num_householder * E->cfg_.gdp_v_head_dim;
    if (has("gdp_decode_fused_h3")) {
        const std::string d = fh::demangled(o.func);
        if (d.find("H3Stage)1") != std::string::npos || d.find("PrepareQK") != std::string::npos) return true;
        const int M = n(13);
        fold(p(3), conv_layer_bytes(), cb, M, o.raw[16] == o.raw[3], "conv", false);
        fold(p(11), ssm_layer_bytes(), sb, M, o.raw[18] == o.raw[11], "ssm", true);
        return true;
    }
    if (has("gdp_conv1d_silu_k4_prefill_2d")) {
        fold(p(2), conv_layer_bytes(), cb, n(4), false, "conv", false);
        return true;
    }
    if (has("gdp_conv1d_silu_k4_kernel")) {
        fold(p(2), conv_layer_bytes(), cb, n(3), o.raw[5] != 0, "conv", false);
        return true;
    }
    if (has("gdp_recurrence_h3_dk128_dv64_prefill_c16")) {
        fold(p(3), ssm_layer_bytes(), sb, n(5), false, "ssm", true);
        check_rows(p(0), row, n(5));
        return true;
    }
    if (has("gdp_recurrence_h3_dk128_dv64_kernel")) {
        fold(p(3), ssm_layer_bytes(), sb, n(5), o.raw[9] != 0, "ssm", true);
        if (!o.raw[9]) check_rows(p(0), row, n(5));
        return true;
    }
    static const char* prep_qkv = nullptr;
    static bool prep_bf16 = false;
    if (has("gdp_wy_prep_conv_gates_c16")) {
        const size_t a = o.raw.size();
        prep_qkv = p(0);
        prep_bf16 = has("bf16");
        if (o.raw[a - 1] & 1) fold(p(1), conv_layer_bytes(), cb, n(int(a) - 5), false, "conv", false, true);
        return true;
    }
    if (has("gdp_wy_stage23_from_prep_c16")) {
        fold(p(5), ssm_layer_bytes(), sb, n(8), false, "ssm", true, true);
        if (prep_bf16) {
            if (prep_qkv != reinterpret_cast<const char*>(g_base[0])) {
                std::printf("STATE bf16 rows shifted\n");
                ++g_state_bad;
            }
            g_prev_layer = g_last_layer;
            g_prev_rows = n(7) + n(8);
        } else check_rows(prep_qkv + size_t(n(7)) * size_t(row) * 4, row, n(8));
        return true;
    }
    if (has("gdp_wy_bt32_stage23")) {
        if (n(13) == 0) {
            fold(p(7), ssm_layer_bytes(), sb, n(10), false, "ssm", true, true);
            check_rows(p(0) + size_t(n(9)) * size_t(row) * 4, row, n(10));
        }
        return true;
    }
    if (has("wide_res_")) {
        for (size_t i = 0; i + 3 < o.raw.size(); ++i)
            if (o.raw[i] == reinterpret_cast<uint64_t>(E->d_final_read_logit_)) {
                sync_hist();
                const bool dual = has("dual_read");
                const int M = n(int(i) + (dual ? 6 : 3));
                char* out = p(int(i) + 2);
                const size_t rb = size_t(E->cfg_.residual_dim()) * (E->d_streams_hi_ ? 2 : 4);
                const char* s0 =
                    reinterpret_cast<const char*>(E->d_streams_hi_ ? (void*)E->d_streams_hi_ : (void*)E->d_streams_);
                const int r0 = int(size_t(p(0) - s0) / rb);
                for (int r = 0; r < M && size_t(g_pass_lo + r0 + r) < P.size(); ++r)
                    std::memcpy(out + size_t(r) * size_t(E->cfg_.dim) * 4, &P[size_t(g_pass_lo + r0 + r)], 8);
            }
        return has("wide_res_init") ? false : true;
    }
    return false;
}
static void check_snapshots(bool prefill) {  // a snapshot must hold the state of exactly its own position; decode does
                                             // not emulate the trunk hidden
    sync_hist();
    static std::set<uint64_t> seen;
    for (auto& [h, st] : E->prefix_state_ring_) {
        uint64_t key;
        std::memcpy(&key, &h, 8);
        if (!seen.insert(key).second) continue;
        const uint8_t* b = st.state_bytes->data();
        const int64_t pos = st.prefix_len;
        ++g_snaps;
        bool ok = pos % 256 == 0 && size_t(pos) <= P.size();
        for (int l = 0; ok && l < 32; ++l) {
            St s, c;
            std::memcpy(&s, b + size_t(l) * ssm_layer_bytes(), 16);
            std::memcpy(&c, b + E->gdp_state_elems_ * 4 + size_t(l) * conv_layer_bytes(), 16);
            if (s.pos != pos || s.h != ph(pos)) {
                bad("snapshot ssm", l, s);
                ok = false;
            }
            if (c.pos != pos || c.h != ph(pos)) {
                bad("snapshot conv", l, c);
                ok = false;
            }
        }
        uint64_t hid;
        std::memcpy(&hid, b + E->gdp_state_elems_ * 4 + E->gdp_conv_elems_ * 4, 8);
        if (ok && prefill && hid != ph(pos)) {
            bad("snapshot hidden", -1, St{pos, hid});
            ok = false;
        }
        if (!ok) ++g_state_bad;
        g_snap_digest += mix(key ^ mix(uint64_t(pos)));
    }
}
static void on_exec(const fh::Op& o) {
    if (state_kernel(o)) return;
    if (o.name.find("wide_res_init_fp24") != std::string::npos) {  // the residual really is overwritten
        const size_t n = size_t(int32_t(o.raw[3])) * size_t(E->cfg_.residual_dim());
        std::memset(reinterpret_cast<void*>(o.raw[1]), 0xA5, n * 2);
        std::memset(reinterpret_cast<void*>(o.raw[2]), 0x5A, n);
        ++g_scribbles;
        return;
    }
    if (o.name.find("dsa_kv_quant_store") != std::string::npos) {
        const bool eden = o.name.find("eden") != std::string::npos;
        uint8_t* kv = reinterpret_cast<uint8_t*>(o.raw[2]);
        bool vram;
        int l = layer_of(kv, vram);
        const int32_t* dp = reinterpret_cast<const int32_t*>(o.raw[eden ? 7 : 6]);
        const int past = dp ? *dp : int(int32_t(o.raw[3])), M = int(int32_t(o.raw[4]));
        int row0 = past;  // token of the first stored row
        if (l < 0) {
            if (!eden || !E->pageable_8m_runtime_active() || kv != E->d_pageable_kv_bounce_) return;  // MTP KV
            // After the spill the rows go through a bounce buffer, chunk after chunk of the running pass.
            l = int(int32_t(o.raw[6]));
            if (g_bounce_pass[l] != g_passes) g_bounce_next[l] = g_pass_lo;
            g_bounce_pass[l] = g_passes;
            row0 = g_bounce_next[l];
            g_bounce_next[l] += M;
        } else if (E->d_dsa_kv_pageable_ && E->pageable_8m_runtime_active()) ++g_native_stores;
        sync_hist();
        for (int m = 0; m < M && size_t(row0 + m) < P.size(); ++m) {
            uint8_t* r = kv + size_t(past + m) * E->dsa_kv_row_bytes_;
            if (vram) put_row(r, stamp(l, row0 + m));
            else g_flight[r] = stamp(l, row0 + m);
        }
        ++g_stores;
        return;
    }
    const bool gather =
        o.name.find("dsa_eu_gather") != std::string::npos || o.name.find("dsa_union") != std::string::npos;
    const uint8_t* kv = reinterpret_cast<const uint8_t*>(o.raw[gather ? 0 : 1]);
    bool vram;
    const int l = layer_of(kv, vram);
    if (l < 0) {
        ++g_other;
        return;
    }  // staged copy, checked where it was gathered from
    sync_hist();
    ++g_reads;
    g_gather += gather;
    (vram ? g_vram : g_host)++;
    for (size_t p = 0; p < P.size(); ++p) {
        const uint8_t* r = kv + p * E->dsa_kv_row_bytes_;
        ++g_rows;
        if (!row_is(r, stamp(l, int(p)), /*gpu_view=*/true)) {
            if (g_bad++ < 5)
                std::printf("STALE layer %d row %zu of %zu (%s) by %s\n", l, p, P.size(), vram ? "VRAM" : "host",
                            o.name.c_str());
            return;
        }
    }
}
// After the spill the host pool is the only complete copy of the KV.
static void check_pool() {
    if (!E->pageable_8m_runtime_active() || !E->h_dsa_kv_pageable_) return;
    sync_hist();
    ++g_pool_checks;
    const size_t n = std::min(P.size(), size_t(std::max(0, E->cur_pos_)));
    for (int l = 0; l < E->cfg_.num_dsa_layers; ++l)
        for (size_t p = 0; p < n; ++p)
            if (!row_is(E->h_dsa_kv_pageable_ + size_t(l) * E->dsa_kv_pageable_layer_bytes_ + p * E->dsa_kv_row_bytes_,
                        stamp(l, int(p)), /*gpu_view=*/true)) {
                if (g_bad++ < 5) std::printf("STALE pool row %zu of %zu, layer %d\n", p, n, l);
                return;
            }
}
static long g_pf_passes = 0;
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    NemoChonkInitOptions o;
    o.max_seq_len = atoi(argv[2]);
    o.prefill_chunk = atoi(argv[3]);
    o.kv_cache_mode = "k4v2";
    o.prefix_kv_budget_gb = 1.0f;
    o.prefix_ring_ram_mib = 256;
    NemoChonkEngine e;
    E = &e;
    e.init(argv[1], o);
    fh::watch() = {"dsa_kv_quant_store",
                   "dsa_sparse_mqa",
                   "dsa_eu_gather",
                   "dsa_union",
                   "wide_res_init_fp24",
                   "gdp_decode_fused_h3",
                   "gdp_conv1d_silu_k4",
                   "gdp_recurrence_h3",
                   "gdp_wy_prep_conv_gates_c16",
                   "gdp_wy_stage23_from_prep_c16",
                   "gdp_wy_bt32_stage23",
                   "wide_res_read",
                   "wide_res_write_and_dual_read"};
    fh::on_exec = on_exec;
    fh::on_sync = land_rows;
    fh::on_copy = before_copy;
    bases(g_base);
    std::mt19937 rng(atoi(argv[4]));
    const int rounds = atoi(argv[5]), maxc = atoi(argv[6]);
    std::vector<std::vector<int64_t>> chats(3);
    int flips = 0, restored = 0, prefills = 0, steps = 0, cuts = 0;
    bool was = false;
    for (int r = 0; r < rounds; ++r) {
        auto& c = chats[rng() % 3];
        if (c.empty()) c = {int64_t(1000 + rng() % 1000)};
        const int big = getenv("BIG") ? atoi(getenv("BIG")) : 9000;
        const int add = (rng() % 4 == 0) ? 3000 + rng() % big : 20 + rng() % 1500;
        if (int(c.size()) + add > maxc) {
            c.resize(size_t(rng() % (maxc / 2)) + 1);
            ++cuts;
        }
        for (int i = 0; i < add; ++i) c.push_back(1000 + rng() % 90000);
        const int p0 = g_passes;
        const long sh0 = g_shifted;
        bases(g_base);
        e.eval_prefill(c.data(), int(c.size()));
        (void)sh0;
        {
            const float* now[7];
            bases(now);
            for (int i = 0; i < 7; ++i)
                if (now[i] != g_base[i]) {
                    std::printf("STATE row buffer %d moved after a prefill\n", i);
                    ++g_state_bad;
                    break;
                }
        }
        g_pf_passes += g_passes - p0;
        check_snapshots(true);
        check_pool();
        ++prefills;
        restored += e.last_prefill_reused() > 0;
        for (int s = 0, n = 1 + rng() % 40; s < n; ++s, ++steps) {
            if (rng() % 3 == 0) {
                e.eval_step(5, e.cur_pos_, false);
            } else {
                const int K = 1 + rng() % 3;
                std::vector<int64_t> d(K);
                for (auto& x : d) x = rng() % 3 ? 0 : 7;
                e.verify_draft_tokens(5, d.data(), K, false);
            }
            if (e.kv_mirror_.active() != was) {
                was = !was;
                ++flips;
            }
            check_snapshots(false);
            if (s % 8 == 0) check_pool();
            if (rng() % 30 == 0 && e.cur_pos_ > 600) e.truncate_to(e.cur_pos_ - 1 - int(rng() % 500));
        }
        if (rng() % 3 == 0) e.capture_prefix_snapshot();
        check_snapshots(false);
        check_pool();
        c.assign(e.history_ids_.begin(), e.history_ids_.end());
        if (rng() % 2 && c.size() > 50) { c.resize(c.size() - rng() % 40); }  // client drops part of the answer
    }
    std::printf(
        "seed %s: prefills %d (reused %d, cuts %d) steps %d | stores %ld reads %ld (VRAM %ld, host %ld, of these "
        "gathers %ld; staged %ld) rows checked %ld mirror flips %d pool checks %ld native stores %ld | STALE %ld\n",
        argv[4], prefills, restored, cuts, steps, g_stores, g_reads, g_vram, g_host, g_gather, g_other, g_rows, flips, g_pool_checks,
        g_native_stores, g_bad);
    std::printf(
        "        state updates %ld, snapshots checked %ld (digest %016llx), trunk passes in prefill %ld, shifted "
        "halves %ld | WRONG STATE %ld\n",
        g_folds, g_snaps, (unsigned long long)g_snap_digest, g_pf_passes, g_shifted, g_state_bad);
    std::fflush(stdout);
    _Exit(g_bad || g_state_bad ? 1 : 0);
}
