// Wave-123 C: 5L Repo-KV slab full scan [0, repo_tokens) + short-chat online-LSE decode merge. 0% GPU.
//
// Part 1 drives the pure helpers of nemochonk_repo_kv_slab_5l_decode.hpp - the exact functions the DSA
// mixer in nemochonk_engine.cu calls: the whole-slab window (Bug 1: the blueprint window
// [past_len, past_len + M) scanned M session-offset slab rows) and the long/short regime split (Bug 2:
// the hook demanded pro7_remote(total_pos), so a chat below the crossover never queried the slab).
//
// Part 2 is end to end over POSIX shared memory: the real Pro7IpcClient talks to the sidecar's own
// pro7_exec_cmd (Op 17 unpacker, Op 18 scan / select / MQA from pro7_dsa_kernels_gfx906.cu) on the
// 60-CTA fiber emulator of test_pro7_sidecar_cpu.cpp - not a re-implementation. A 9,000-row slab
// carries a needle at row 7,500. A past_len = 64 short chat (far below the Pro VII crossover and below
// dsa_topk: dense dpos mode) acquires slot 0, queries the WHOLE slab with the helper's window, and the
// FP32 online-LSE merge of its session attention with the slab result must match a dense FP64
// reference over the union of the selected rows to < 2e-6. The blueprint window is shown to be in
// bounds (so the client accepted it silently) yet blind to the needle.
//
// The XTX session MQA kernel itself is not executed here (gfx1100 device code); its O/LSE for the
// session rows is the FP64 reference of the same K4V2 rows, cast to FP32. The Wave-121-C LSE export it
// uses is covered by test_w121_c_lastkv_v2_cpu.
#define main w114_main
#include "../pro7_sidecar/test_pro7_sidecar_cpu.cpp"
#undef main
#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_repo_kv_slab_5l_decode.hpp"

// One use-after-return fake stack per fiber (15,360 of them) costs gigabytes; all other ASan checks stay on.
extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=0"; }

namespace {

namespace ipc = hf::nemochonk::pro7_ipc;
namespace r5 = hf::nemochonk::repo_kv_slab_5l::decode;
namespace ekv = hf::nemochonk::eden_kv;
using L = Pro7ShmLayout;

constexpr uint32_t kN = 9000u;        // mounted repo_tokens
constexpr uint32_t kNeedle = 7500u;   // the row only a full scan can see
constexpr uint32_t kTopK = 256u;   // selected live rows per query (the needle is top-1 of 9,000 regardless);
                                   // the fiber emulator's MQA phase costs ~2 ms per selected row under ASan and
                                   // the client clamps query waits to kMaxTimeoutMs = 5 s, so 2048 would flirt
                                   // with the ceiling on a loaded host.
constexpr uint32_t kPast = 64u;       // the short chat's history (total_pos = 65 <= dsa_topk)
constexpr uint32_t kSession = kPast + 1u;
constexpr uint32_t kM = 1u;
constexpr double kScale = 1.0 / 16.0; // dsa_scale = 1 / sqrt(256), used by both MQAs

// ---------------------------------------------------------------------------
// Pure helpers (Part 1)
// ---------------------------------------------------------------------------

void test_window_and_regime() {
    // Bug 1: the whole mounted slab, never a session position.
    Pro7RepoSlabMeta meta{};
    meta.slab_id = 7u; meta.num_tokens = 500000u; meta.generation = 3u; meta.valid_layers_mask = kRepoSlabLayerMask;
    const auto w = r5::query_window(meta);
    CHECK(w.tok_offset == 0u && w.tok_len == 500000u && (w.flags & kLiveMemFlagBosStripped));
    CHECK(!(w.tok_offset == 128u && w.tok_len == 4u)); // NOT {past_len = 128, M = 4}
    CHECK(r5::window_ok(w, meta, 3u) && r5::window_ok(w, meta, 7u));
    // The blueprint window [past_len, past_len + M) is in bounds, yet is not the slab.
    const Pro7LiveMemCardSpan blueprint{128u, 4u, kLiveMemFlagBosStripped, 0.f};
    CHECK(uint64_t{blueprint.tok_offset} + blueprint.tok_len <= meta.num_tokens);
    CHECK(!r5::window_ok(blueprint, meta, 3u));
    CHECK(!r5::window_ok({500000u, 0u, kLiveMemFlagBosStripped, 0.f}, meta, 3u)); // empty span
    CHECK(!r5::window_ok(r5::query_window(Pro7RepoSlabMeta{}), Pro7RepoSlabMeta{}, 3u)); // nothing mounted
    Pro7RepoSlabMeta partial = meta; partial.valid_layers_mask = 0xF0u; // qo 3 still being appended
    CHECK(!r5::window_ok(r5::query_window(partial), partial, 3u) && r5::window_ok(r5::query_window(partial), partial, 4u));
    partial.valid_layers_mask = 0x78u;                                      // qo 7 still being appended
    CHECK(!r5::window_ok(r5::query_window(partial), partial, 7u) && r5::window_ok(r5::query_window(partial), partial, 6u));
    CHECK(!r5::window_ok({0u, 499999u, kLiveMemFlagBosStripped, 0.f}, meta, 3u)); // must be exactly [0, repo_tokens)
    CHECK(!r5::window_ok(Pro7LiveMemCardSpan{0u, 500000u, 0u, 0.f}, meta, 3u));   // BOS-strip flag required
    CHECK(!r5::window_ok(w, meta, 2u) && !r5::window_ok(w, meta, 8u));             // qo 3..7 only

    // Slot-0 acquisition publishes the per-layer mask; one atomic load answers "armed".
    CHECK(r5::layer_armed(0xF8u, 3) && r5::layer_armed(0xF8u, 7));
    CHECK(!r5::layer_armed(0xF8u, 2) && !r5::layer_armed(0xF8u, 8) && !r5::layer_armed(0xF8u, -1));
    CHECK(!r5::layer_armed(0x78u, 7) && !r5::layer_armed(0u, 3) && !r5::layer_armed(0u, 7));

    // Bug 2: the regime split. `pro7_remote` is the engine's crossover test on total_pos (393,216).
    // Short/hot chat: total_pos = 100 (<= dsa_topk, dense dpos) and 128 (sparse dpos) are both below it.
    for (const int total_pos : {100, 128, 2048, 393215}) {
        const auto r = r5::regime(true, total_pos >= 393216, /*capturing=*/false, kM, /*solo=*/true);
        CHECK(r.short_session && !r.long_session);
    }
    CHECK(r5::regime(true, false, false, 4, true).short_session); // M = 4 verify rows as well
    const auto spilled = r5::regime(true, true, false, kM, true);
    CHECK(spilled.long_session && !spilled.short_session);
    // Inactive (default NEFON_PRO7_REPO_KV_SLAB_5L=0: query_active == 0 -> layer_armed false): no intercept at all.
    CHECK(!r5::regime(false, false, false, kM, true).short_session && !r5::regime(false, false, false, kM, true).long_session);
    CHECK(!r5::regime(false, true, false, kM, true).long_session);
    // Graph capture, batch packets, M outside 1..kMaxDecodeM: neither regime.
    CHECK(!r5::regime(true, false, true, kM, true).short_session && !r5::regime(true, true, true, kM, true).long_session);
    CHECK(!r5::regime(true, false, false, kM, false).short_session && !r5::regime(true, true, false, kM, false).long_session);
    CHECK(!r5::regime(true, false, false, 0, true).short_session && !r5::regime(true, false, false, int(kMaxDecodeM) + 1, true).short_session);
    CHECK(r5::regime(true, false, false, int(kMaxDecodeM), true).short_session);
    // Graph replay is blocked only while a slab is acquired.
    CHECK(!r5::graphs_blocked(0u) && r5::graphs_blocked(0xF8u) && r5::graphs_blocked(0x78u));
}

// ---------------------------------------------------------------------------
// Rows: slab with a needle, session history, and FP64 references
// ---------------------------------------------------------------------------

struct Pool {
    std::array<std::vector<uint8_t>, kRepoSlabLayers> kv, idx; // sidecar layout: 240 B / 72 B rows
    std::vector<uint8_t> ses_kv, ses_idx;                      // the chat's own 65 rows (same layout)
    std::vector<float> q, qi, w;                               // the chat's query (M = 1): Q [16][256], Q_idx [4][128], W [4]
    explicit Pool(uint32_t seed) : q(kQHeads * kHeadDim), qi(kIdxHeads * kIdxDim), w(kIdxHeads) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> d(-1.f, 1.f), wp(0.25f, 1.5f);
        for (auto& v : q) v = pro7_fp16_to_f32(pro7_f32_to_fp16(d(rng)));
        for (auto& v : qi) v = pro7_fp16_to_f32(pro7_f32_to_fp16(d(rng)));
        for (auto& v : w) v = wp(rng); // every indexer head pushes a matching key up: the needle wins
        for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
            const uint32_t qo = kRepoSlabFirstQo + l;
            const auto rk = ekv::make_rademacher_signs(qo, ekv::kRoleKey);
            const auto rv = ekv::make_rademacher_signs(qo, ekv::kRoleValue);
            EmuRig gen(kN);
            fill_random(gen, kN, rng); // random INT4 keys, small K/V scales
            kv[l].assign(size_t{kN} * kK4V2RowBytes, 0u);
            for (uint32_t t = 0; t < kN; ++t)
                std::memcpy(kv[l].data() + size_t{t} * kK4V2RowBytes, gen.k4v2.data() + size_t{t} * kK4V2RowBytes, kK4V2RowBytes);
            idx[l] = gen.idx_i4;

            // Needle: K = pack(q) so q.k is the largest logit in the slab; V = a large random vector
            // (8x the usual magnitude), both through the production Eden pack with the layer's seeds.
            ekv::EdenK4V2Slot slot{};
            ekv::pack_k4(q.data(), slot.k4.data(), &slot.k_scale_eff, rk); // aligned with head 0
            std::vector<float> vraw(kHeadDim);
            for (auto& v : vraw) v = 8.f * pro7_fp16_to_f32(pro7_f32_to_fp16(d(rng)));
            ekv::pack_v2(vraw.data(), slot.v2.data(), &slot.v_scale_eff, rv);
            uint8_t* row = kv[l].data() + size_t{kNeedle} * kK4V2RowBytes;
            std::memcpy(row, slot.k4.data(), 128u);
            std::memcpy(row + 128u, slot.v2.data(), 64u);
            for (uint32_t g = 0; g < 8u; ++g) { // the quant-store kernel repeats each FP16 scale over its lane
                std::memcpy(row + 192u + 2u * g, &slot.k_scale_eff, 2u);
                std::memcpy(row + 208u + 2u * g, &slot.v_scale_eff, 2u);
            }
            // Index key: the row's own, with its 4 group scales x1000 (every head's dot is positive
            // after the sign fix below), so the indexer ranks the needle first.
            uint8_t* irow = idx[l].data() + size_t{kNeedle} * kIdxI4RowBytes;
            EmuRig one(kNeedle + 2u);
            one.M = 1u; one.past = kNeedle + 1u; one.hot = kNeedle; one.causal = false;
            for (size_t i = 0; i < q.size(); ++i) one.query[i] = pro7_f32_to_fp16(q[i]);
            for (size_t i = 0; i < qi.size(); ++i) one.query[q.size() + i] = pro7_f32_to_fp16(qi[i]);
            std::copy(w.begin(), w.end(), one.wproj.begin());
            one.idx_i4.assign(idx[l].begin(), idx[l].end());
            std::vector<std::vector<uint32_t>> key;
            ref_scan_keys(one, key);
            if (pro7_score_key(0.f) >= key[0][0]) { // relu(0) would rank above it: every head <= 0
                for (uint32_t b = 0; b < 64u; ++b) irow[b] = uint8_t(((-irow[b]) & 0x0Fu) | (((-int(irow[b] >> 4)) & 0x0Fu) << 4));
                one.idx_i4.assign(idx[l].begin(), idx[l].end());
                ref_scan_keys(one, key);
            }
            CHECK(key[0][0] > pro7_score_key(0.f));
            for (uint32_t g = 0; g < 4u; ++g) {
                uint16_t h; std::memcpy(&h, irow + 64u + 2u * g, 2u);
                const float s = 1000.f * pro7_fp16_to_f32(h);
                CHECK(std::isfinite(s) && s < 65504.f);
                h = pro7_f32_to_fp16(s);
                std::memcpy(irow + 64u + 2u * g, &h, 2u);
            }
        }
        // The chat's own history: 65 rows with larger scales, so session and slab masses are comparable.
        EmuRig ses(kSession);
        std::uniform_real_distribution<float> scales(0.5f, 2.0f);
        fill_random(ses, kSession, rng);
        for (uint32_t t = 0; t < kSession; ++t) {
            uint8_t* r = ses.k4v2.data() + size_t{t} * kK4V2RowBytes;
            const uint16_t ks = pro7_f32_to_fp16(scales(rng)), vs = pro7_f32_to_fp16(scales(rng));
            for (uint32_t g = 0; g < 8u; ++g) {
                std::memcpy(r + 192u + 2u * g, &ks, 2u);
                std::memcpy(r + 208u + 2u * g, &vs, 2u);
            }
        }
        ses_kv.assign(ses.k4v2.begin(), ses.k4v2.begin() + size_t{kSession} * kK4V2RowBytes);
        ses_idx.assign(ses.idx_i4.begin(), ses.idx_i4.begin() + size_t{kSession} * kIdxI4RowBytes);
    }
};

// The indexer's view of slab layer `l` over the absolute window [lo, lo + len): keys and top-K ids.
std::vector<std::vector<uint32_t>> slab_keys(const Pool& pool, uint32_t l, uint32_t lo, uint32_t len) {
    EmuRig ref(kN);
    ref.M = kM; ref.past = lo + len; ref.hot = lo; ref.causal = false;
    ref.idx_i4 = pool.idx[l];
    for (size_t i = 0; i < pool.q.size(); ++i) ref.query[i] = pro7_f32_to_fp16(pool.q[i]);
    for (size_t i = 0; i < pool.qi.size(); ++i) ref.query[pool.q.size() + i] = pro7_f32_to_fp16(pool.qi[i]);
    std::copy(pool.w.begin(), pool.w.end(), ref.wproj.begin());
    std::vector<std::vector<uint32_t>> keys;
    ref_scan_keys(ref, keys);
    return keys;
}

struct Attn { std::vector<double> o, lse; std::vector<int32_t> ids; }; // o[h * 256 + d], lse[h]

// Dense FP64 attention of the 16 query heads over `rows` (bank base, row id): softmax of
// dsa_scale * q_h . k with the production Eden K4V2 unpack, one LSE per head.
Attn dense_reference(const Pool& pool, uint32_t qo, const std::vector<std::pair<const uint8_t*, int32_t>>& rows) {
    const auto rk = ekv::make_rademacher_signs(qo, ekv::kRoleKey);
    const auto rv = ekv::make_rademacher_signs(qo, ekv::kRoleValue);
    Attn a;
    a.o.assign(kQHeads * kHeadDim, 0.0);
    a.lse.assign(kQHeads, 0.0);
    const size_t n = rows.size();
    std::vector<std::array<float, 256>> kf(n), vf(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* row = rows[i].first + size_t(rows[i].second) * kK4V2RowBytes;
        uint16_t ks, vs;
        std::memcpy(&ks, row + 192, 2);
        std::memcpy(&vs, row + 208, 2);
        ekv::unpack_k4(row, ks, rk, kf[i].data());
        ekv::unpack_v2(row + 128, vs, rv, vf[i].data());
    }
    std::vector<double> logit(n);
    for (uint32_t h = 0; h < kQHeads; ++h) {
        const float* qh = pool.q.data() + size_t(h) * kHeadDim;
        double top = -1e300;
        for (size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (uint32_t d = 0; d < kHeadDim; ++d) acc += double(qh[d]) * double(kf[i][d]);
            logit[i] = kScale * acc;
            top = std::max(top, logit[i]);
        }
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double p = std::exp(logit[i] - top);
            sum += p;
            for (uint32_t d = 0; d < kHeadDim; ++d) a.o[size_t(h) * kHeadDim + d] += p * double(vf[i][d]);
        }
        for (uint32_t d = 0; d < kHeadDim; ++d) a.o[size_t(h) * kHeadDim + d] /= sum;
        a.lse[h] = top + std::log(sum);
    }
    return a;
}

std::vector<std::pair<const uint8_t*, int32_t>> rows_of(const uint8_t* bank, const std::vector<int32_t>& ids) {
    std::vector<std::pair<const uint8_t*, int32_t>> rows;
    for (auto id : ids) rows.emplace_back(bank, id);
    return rows;
}

// Dense FP64 reference over the UNION of the session rows and the slab selection: what the online-LSE
// merge of the two FP32 parts must reproduce, per head.
Attn union_reference(const Pool& pool, uint32_t qo, uint32_t l) {
    std::vector<int32_t> ids(kSession);
    for (uint32_t t = 0; t < kSession; ++t) ids[t] = int32_t(t);
    auto rows = rows_of(pool.ses_kv.data(), ids);
    auto slab = rows_of(pool.kv[l].data(), ref_topk(slab_keys(pool, l, 0u, kN)[0], kTopK, 0u));
    rows.insert(rows.end(), slab.begin(), slab.end());
    return dense_reference(pool, qo, rows);
}

double max_diff(const std::vector<double>& ref, const float* got) {
    double e = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::fabs(ref[i] - double(got[i])));
    return e;
}
double max_diff(const std::vector<double>& ref, const std::vector<float>& got) { return max_diff(ref, got.data()); }

// ---------------------------------------------------------------------------
// SHM peer running the real gfx906 command handler (same rig as test_w123_b)
// ---------------------------------------------------------------------------

struct Sidecar {
    char path[32] = "/dev/shm/w123c-XXXXXX";
    uint8_t* base = nullptr;
    Pro7ShmHeader* hdr = nullptr;
    EmuRig rig{kN};
    std::array<std::vector<uint8_t>, kRepoSlabLayers> kv, idx; // separate arrays: ASan redzones
    Pro7RepoSlabMeta meta{};
    std::vector<uint8_t> cmd_slab, rsp_slab, app_slab;
    alignas(64) Pro7CmdDesc cmd{};
    uint32_t gen = 0u, caps = 0u;
    std::vector<std::array<uint32_t, 3>> scans; // (layer, tok_offset, tok_len) as received
    uint32_t appends = 0u;
    std::atomic<bool> stop{false};
    std::thread worker;

    Sidecar() {
        const int fd = mkstemp(path);
        CHECK(fd >= 0 && ftruncate(fd, L::kTotalBytes) == 0);
        base = static_cast<uint8_t*>(mmap(nullptr, L::kTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        if (base == MAP_FAILED) std::abort();
        close(fd);
        hdr = new (base + L::kHeaderOffset) Pro7ShmHeader{};
        auto* cmds = new (base + L::kCmdRingOffset) Pro7CmdRing{};
        auto* rsps = new (base + L::kRspRingOffset) Pro7RspRing{};
        hdr->magic0 = kShmMagic0;
        hdr->magic1 = kShmMagic1;
        hdr->abi_ver = kShmAbiVer;
        hdr->arena_bytes = 15ull * kGiB;
        hdr->max_ctx = kN;
        caps = kPro7CapLiveMem | kPro7CapRepoSlab5L;
        hdr->flags = caps;
        cmd_slab.assign(L::kQoSlotBytes, 0u);
        rsp_slab.assign(L::kQoSlotBytes, 0u);
        app_slab.assign(L::kAppendSlotBytes, 0u);
        rig.query.assign(decode_req_bytes(kMaxDecodeM) / sizeof(uint16_t), 0u);
        rig.st.d_query = rig.query.data();
        rig.fill_ctx();
        for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
            kv[l].assign(size_t{kN} * kK4V2RowBytes, 0xEEu);
            idx[l].assign(size_t{kN} * kIdxI4RowBytes, 0xEEu);
            rig.st.d_repo_kv[l] = kv[l].data();
            rig.st.d_repo_idx[l] = idx[l].data();
        }
        rig.st.d_repo_meta = &meta;
        rig.st.repo_slab_tokens = kN;
        rig.st.brain_caps_mask = caps;
        rig.st.d_cur_cmd = &cmd;
        rig.st.d_append_slab_host = app_slab.data();
        hdr->ready_flag.store(1);
        worker = std::thread([this, cmds, rsps] {
            while (!stop.load()) {
                Pro7CmdDesc c{};
                if (!cmds->try_pop(c)) { std::this_thread::yield(); continue; }
                Pro7RspDesc r{};
                if (!handle(c, r)) continue;
                sign_rsp(r);
                CHECK(rsps->try_push(r));
            }
        });
    }
    ~Sidecar() {
        stop.store(true);
        worker.join();
        munmap(base, L::kTotalBytes);
        unlink(path);
    }

    bool handle(const Pro7CmdDesc& c, Pro7RspDesc& r) {
        r.seq = c.seq;
        r.layer = c.layer;
        r.payload_offset = c.payload_offset;
        if (!validate_cmd(c, L::kQoSlabBytes, L::kAppendSlabBytes, kN, 1u, 0ull, caps, kN)) {
            r.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            return true;
        }
        if (c.opcode == static_cast<uint16_t>(Pro7Opcode::PingRttBench)) {
            r.aux = c.aux;
            r.payload_bytes = c.payload_bytes;
            return true;
        }
        if (!is_repo_slab_ctl(c) && !is_repo_slab_scan(c)) return true; // connect / reset: Ok
        const bool append = is_repo_slab_append(c);
        cmd = c; // as the relay does: payload into the GPU-visible slab, then the descriptor
        cmd.payload_offset = 0u;
        const auto* src = base + (append ? L::kAppendSlabOffset : L::kQoSlabOffset) + c.payload_offset;
        if (append) {
            cmd.flags |= kPro7FlagCoherentAppend;
            std::memcpy(app_slab.data(), src, c.payload_bytes);
        } else if (c.payload_bytes) {
            std::memcpy(cmd_slab.data(), src, c.payload_bytes);
            const auto& h = *reinterpret_cast<const Pro7LiveMemAttnReqHdr*>(cmd_slab.data());
            const auto& w = *reinterpret_cast<const Pro7LiveMemCardSpan*>(cmd_slab.data() + sizeof(h));
            scans.push_back({c.layer, w.tok_offset, w.tok_len});
            CHECK(h.n_tokens == c.n_tokens && h.total_card_tokens == c.topk);
        }
        exec(r);
        if (append) {
            ++appends;
        } else if (r.payload_bytes) {
            std::memcpy(base + L::kQoSlabOffset + c.payload_offset, rsp_slab.data(), r.payload_bytes);
        }
        return true;
    }

    void exec(Pro7RspDesc& r) {
        sign_cmd(cmd);
        std::fill(rig.sh_raw.begin(), rig.sh_raw.end(), 0xCDu); // LDS is never zeroed by hardware
        for (int c = 0; c < 60; ++c) {
            Pro7PollCtx& x = rig.sh(c).ctx;
            std::memset(static_cast<void*>(&x), 0, sizeof(x));
            x.st = &rig.st;
            x.d_qo_cmd_slab = cmd_slab.data();
            x.d_qo_rsp_slab = rsp_slab.data();
            x.qo_slab_bytes = cmd_slab.size();
            x.append_slab_bytes = app_slab.size();
            x.cur_num_slots = 1u;
            x.cur_slot_stride = kN;
            x.local_gen = gen;
        }
        g_emu_bar_cnt = rig.bar_cnt.data();
        pro7emu::g_sched_stack = mmap(nullptr, pro7emu::kStackBytes, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        pro7emu::g_sched_fake = nullptr;
        pro7emu::g_body = [&](int c) { pro7_exec_cmd(rig.sh(c)); };
        pro7emu::g_failed = false;
        pro7emu::g_fail_msg.clear();
        const bool ok = pro7emu::emu_run();
        munmap(pro7emu::g_sched_stack, pro7emu::kStackBytes);
        CHECK(ok);
        const Pro7PollCtx& x = rig.sh(0).ctx;
        gen = x.local_gen;
        r.status = x.status;
        r.payload_bytes = x.rsp_bytes;
        r.aux = x.rsp_aux;
        r.reserved = x.rsp_reserved;
    }
};

// Only the first `count` ids are the selection; the rest of the buffer keeps older scans.
bool ids_contain(const EmuRig& rig, int32_t id, uint32_t count) {
    for (uint32_t j = 0; j < count; ++j) if (rig.ids[j] == id) return true;
    return false;
}

// ---------------------------------------------------------------------------
// End to end (Part 2)
// ---------------------------------------------------------------------------

void test_e2e(const Pool& pool) {
    Sidecar car;
    ipc::Pro7IpcClient client;
    // Query waits are clamped to kMaxTimeoutMs (5 s) by the client; ask for the maximum.
    CHECK(client.connect(car.path, ipc::kMaxTimeoutMs, 30000));
    CHECK(client.supports_repo_slab_5l());
    // Nothing acquired: the mixer's single atomic read says "off"; the RPC is refused client-side.
    CHECK(client.repo_slab_5l_query_active() == 0u && !r5::graphs_blocked(client.repo_slab_5l_query_active()));
    std::vector<float> ro(kQHeads * kHeadDim), rl(kQHeads);
    CHECK(!client.query_repo_slab_5l(3u, kM, pool.q.data(), pool.qi.data(), pool.w.data(), kTopK,
                                     {0u, kN, kLiveMemFlagBosStripped, 0.f}, ro.data(), rl.data(), kPro7FlagEden));
    CHECK(car.scans.empty());

    // Mount, then stream 4,096 + 4,096 + 808 rows into each of the five layers through the real Op 17.
    Pro7RepoSlabMeta meta{};
    CHECK(client.mount_repo_slab_5l(kN, 1u, meta));
    CHECK(meta.slab_id == 1u && meta.num_tokens == kN && meta.generation != 0u && meta.valid_layers_mask == 0u);
    const auto window = r5::query_window(meta);
    CHECK(window.tok_offset == 0u && window.tok_len == kN);
    CHECK(!r5::window_ok(window, meta, 3u)); // rows still landing
    for (uint32_t start = 0; start < kN; start += ipc::kMaxAppendChunkTokens) {
        const uint32_t n = std::min(ipc::kMaxAppendChunkTokens, kN - start);
        for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
            const uint32_t qo = kRepoSlabFirstQo + l;
            CHECK(client.append_repo_slab_5l(meta, qo, start,
                std::span<const uint8_t>(pool.kv[l]).subspan(size_t{start} * kK4V2RowBytes, size_t{n} * kK4V2RowBytes),
                std::span<const uint8_t>(pool.idx[l]).subspan(size_t{start} * kIdxI4RowBytes, size_t{n} * kIdxI4RowBytes)));
            meta = client.repo_slab_5l_meta();
        }
    }
    CHECK(car.appends == 15u && meta.valid_layers_mask == kRepoSlabLayerMask);
    for (uint32_t l = 0; l < kRepoSlabLayers; ++l) CHECK(car.kv[l] == pool.kv[l] && car.idx[l] == pool.idx[l]);
    // Complete but not acquired: the window is valid, yet the atomic mask the mixer reads is 0 and the
    // client refuses the scan (query_layers_mask stays 0 until slot 0 acquires).
    CHECK(r5::window_ok(window, meta, 3u));
    CHECK(client.repo_slab_5l_query_active() == 0u && !r5::layer_armed(client.repo_slab_5l_query_active(), 3));
    CHECK(!client.query_repo_slab_5l(3u, kM, pool.q.data(), pool.qi.data(), pool.w.data(), kTopK, window, ro.data(), rl.data(), kPro7FlagEden));
    CHECK(car.scans.empty());

    // Slot 0 acquires the slab: this is the one atomic store the mixer reads on every DSA layer.
    Pro7BcbdTombstoneOverlay none{};
    CHECK(client.set_repo_slab_overlay(meta.slab_id, meta.generation, none, 0u, false, /*acquired=*/true));
    const uint32_t active = client.repo_slab_5l_query_active();
    CHECK(active == kRepoSlabLayerMask && r5::layer_armed(active, 3) && r5::layer_armed(active, 7) && !r5::layer_armed(active, 2));
    CHECK(r5::graphs_blocked(active));
    const auto armed_meta = client.repo_slab_5l_meta();
    const auto armed_window = r5::query_window(armed_meta);
    CHECK(armed_window.tok_offset == 0u && armed_window.tok_len == kN && r5::window_ok(armed_window, armed_meta, 3u));
    // The short chat (past_len = 64, total_pos = 65): below the crossover and below dsa_topk -> short regime.
    CHECK(r5::regime(r5::layer_armed(active, 3), /*pro7_remote=*/65 >= 393216u, /*capturing=*/false, kM, /*solo=*/true).short_session);

    // Session attention of the chat's own 65 rows (dense dpos: all keys), the XTX MQA's O/LSE in FP64.
    std::vector<int32_t> ses_ids(kSession);
    for (uint32_t t = 0; t < kSession; ++t) ses_ids[t] = int32_t(t);
    const auto ses_rows = rows_of(pool.ses_kv.data(), ses_ids);

    double worst_o = 0.0, worst_lse = 0.0, worst_slab_o = 0.0, worst_slab_lse = 0.0;
    for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
        const uint32_t qo = kRepoSlabFirstQo + l;
        // The helper's window goes over the wire verbatim: spans[0] == [0, repo_tokens).
        const size_t scans_before = car.scans.size();
        CHECK(client.query_repo_slab_5l(qo, kM, pool.q.data(), pool.qi.data(), pool.w.data(), kTopK,
                                        armed_window, ro.data(), rl.data(), kPro7FlagEden));
        CHECK(car.scans.size() == scans_before + 1u);
        CHECK(car.scans.back()[0] == qo && car.scans.back()[1] == 0u && car.scans.back()[2] == kN);
        // The real select put the needle into the sidecar's id list.
        CHECK(ids_contain(car.rig, int32_t(kNeedle), kTopK)); // the selection is kTopK live rows
        // The real MQA's FP32 O/LSE against the dense FP64 reference over the same selection.
        const auto ids = ref_topk(slab_keys(pool, l, 0u, kN)[0], kTopK, 0u);
        CHECK(ids.size() == kTopK);
        CHECK(std::find(ids.begin(), ids.end(), int32_t(kNeedle)) != ids.end());
        const auto ref = dense_reference(pool, qo, rows_of(pool.kv[l].data(), ids));
        worst_slab_o = std::max(worst_slab_o, max_diff(ref.o, ro));
        for (uint32_t h = 0; h < kQHeads; ++h) worst_slab_lse = std::max(worst_slab_lse, std::fabs(ref.lse[h] - double(rl[h])));

        // The merge run_mixer performs: (O_session, LSE_session) ++ (O_slab, LSE_slab), online LSE, FP32.
        const auto ses = dense_reference(pool, qo, ses_rows);
        std::vector<float> o_local(kQHeads * kHeadDim), lse_local(kQHeads);
        for (size_t i = 0; i < o_local.size(); ++i) o_local[i] = float(ses.o[i]);
        for (uint32_t h = 0; h < kQHeads; ++h) lse_local[h] = float(ses.lse[h]);
        ipc::merge_local_remote_lse_f32(o_local.data(), lse_local.data(), ro.data(), rl.data(),
                                        o_local.data(), lse_local.data(), kM * kQHeads, kHeadDim);
        const auto uni = union_reference(pool, qo, l);
        const double eo = max_diff(uni.o, o_local);
        double el = 0.0;
        for (uint32_t h = 0; h < kQHeads; ++h) el = std::max(el, std::fabs(uni.lse[h] - double(lse_local[h])));
        std::printf("  w123c qo=%u window=[0,%u) lse_session[h0]=%.4f lse_slab[h0]=%.4f merged[h0]=%.4f  max|dO|=%.3e max|dLSE|=%.3e\n",
                    qo, kN, ses.lse[0], rl[0], lse_local[0], eo, el);
        worst_o = std::max(worst_o, eo);
        worst_lse = std::max(worst_lse, el);
    }
    CHECK(worst_slab_o < 2e-6 && worst_slab_lse < 2e-6);
    CHECK(worst_o < 2e-6 && worst_lse < 2e-6);

    // The blueprint window [past_len, past_len + M) (Bug 1): accepted (in bounds), exactly 4 rows,
    // correct for what it asks, and blind to the needle at 7,500.
    const Pro7LiveMemCardSpan blueprint{kPast, 4u, kLiveMemFlagBosStripped, 0.f};
    CHECK(!r5::window_ok(blueprint, armed_meta, 3u));
    CHECK(client.query_repo_slab_5l(3u, kM, pool.q.data(), pool.qi.data(), pool.w.data(), kTopK,
                                    blueprint, ro.data(), rl.data(), kPro7FlagEden));
    CHECK(car.scans.back()[1] == kPast && car.scans.back()[2] == 4u && !ids_contain(car.rig, int32_t(kNeedle), 4u));
    const auto ref4 = dense_reference(pool, 3u, rows_of(pool.kv[0].data(), {int32_t(kPast), int32_t(kPast + 1), int32_t(kPast + 2), int32_t(kPast + 3)}));
    CHECK(max_diff(ref4.o, ro) < 2e-6);
    const auto ref_full0 = dense_reference(pool, 3u, rows_of(pool.kv[0].data(), ref_topk(slab_keys(pool, 0u, 0u, kN)[0], kTopK, 0u)));
    const double miss = max_diff(ref_full0.o, ro);
    std::printf("  w123c blueprint window [64,68) vs full [0,%u): max|dO|=%.3e (the needle is missing)\n", kN, miss);
    CHECK(miss > 1e-3);
    // A session position beyond the slab is refused by the client (bounds), never silently wrong.
    CHECK(!client.query_repo_slab_5l(3u, kM, pool.q.data(), pool.qi.data(), pool.w.data(), kTopK,
                                     {kN - 2u, 4u, kLiveMemFlagBosStripped, 0.f}, ro.data(), rl.data(), kPro7FlagEden));

    // Release: the mask drops, the intercept is gone, the RPC is refused again.
    CHECK(client.set_repo_slab_overlay(meta.slab_id, meta.generation, none, 0u, false, /*acquired=*/false));
    CHECK(client.repo_slab_5l_query_active() == 0u && !r5::graphs_blocked(client.repo_slab_5l_query_active()));
    const size_t scans_end = car.scans.size();
    CHECK(!client.query_repo_slab_5l(3u, kM, pool.q.data(), pool.qi.data(), pool.w.data(), kTopK, armed_window, ro.data(), rl.data(), kPro7FlagEden));
    CHECK(car.scans.size() == scans_end);
    Pro7RepoSlabMeta cleared = client.repo_slab_5l_meta(); // Clear carries the live id + generation
    CHECK(client.mount_repo_slab_5l(0u, 1u, cleared, hf::pro7_sidecar::Pro7RepoSlabOp::Clear));
    CHECK(car.meta.slab_id == 0u && car.meta.num_tokens == 0u);
    client.disconnect();
    CHECK(!client.supports_repo_slab_5l());
}

} // namespace

int main() {
    test_window_and_regime();
    const Pool pool(123u);
    test_e2e(pool);
    std::printf("test_w123_c_5l_full_repo_decode_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}
