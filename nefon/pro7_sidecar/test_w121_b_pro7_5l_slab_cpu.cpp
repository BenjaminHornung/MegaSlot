// W121-B: dedicated HBM2 5L Repo-KV slab (--repo-slab-tokens, Op 17 control / Op 18 scan). 0% GPU.
//
// Runs the real pro7_exec_cmd from pro7_dsa_kernels_gfx906.cu on the 60-CTA x 4-Wave64 fiber emulator
// of test_pro7_sidecar_cpu.cpp and compares it with independent host references. The grid-barrier
// counter runs on across commands as in the persistent kernel, so a CTA that skips or adds a barrier
// either deadlocks the emulator or ends on a different generation than the others.
#define main w114_main
#include "test_pro7_sidecar_cpu.cpp"
#undef main
#include "nemochonk_repo_kv_slab_5l.hpp"

// A use-after-return fake stack per fiber (15,360 of them) costs 2.4 GB; all other ASan checks stay on.
extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=0"; }

namespace {
namespace rs = hf::nemochonk::repo_kv_slab_5l;
namespace ekv = hf::nemochonk::eden_kv;

constexpr uint32_t kCtlFlags = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagRepoSlabCtl;
constexpr uint32_t kScanFlags = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagRepoSlabScan;
constexpr uint64_t kOff = 4096u; // non-zero payload offset
using Spans = std::vector<Pro7BcbdSpan>;

struct Out {
    bool     ok = false; // no deadlock, every CTA on the same generation and status
    Pro7Status status = Pro7Status::Ok;
    uint32_t bytes = 0u, aux = 0u, barriers = 0u;
    uint64_t reserved = 0u;
};

bool run_fibers(const std::function<void(int)>& body) {
    pro7emu::g_sched_stack = mmap(nullptr, pro7emu::kStackBytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    pro7emu::g_sched_fake = nullptr;
    pro7emu::g_body = body;
    pro7emu::g_failed = false;
    pro7emu::g_fail_msg.clear();
    const bool ok = pro7emu::emu_run();
    munmap(pro7emu::g_sched_stack, pro7emu::kStackBytes);
    return ok;
}

struct SlabRig {
    uint32_t n_slab, pool;
    EmuRig base; // session pool, work buffers and CTA scratch
    std::array<std::vector<uint8_t>, kRepoSlabLayers> kv, idx, src_kv, src_idx; // separate: ASan redzones
    Pro7RepoSlabMeta meta{};
    std::vector<uint8_t> cmd_slab, rsp_slab, app_slab;
    alignas(64) Pro7CmdDesc cmd{};
    uint32_t gen = 0u;
    uint64_t seq = 0u;
    uint32_t caps = kPro7CapLiveMem;

    SlabRig(uint32_t slab, uint32_t pool_tokens, uint32_t seed) : n_slab(slab), pool(pool_tokens), base(pool_tokens) {
        cmd_slab.assign(kOff + repo_slab_scan_req_bytes(kMaxDecodeM, true) + 4096u, 0u);
        rsp_slab.assign(kOff + repo_slab_scan_rsp_bytes(kMaxDecodeM) + 4096u, 0xA5u);
        cmd_slab.resize(std::max(cmd_slab.size(), rsp_slab.size()));
        app_slab.assign(kOff + append_payload_bytes(std::max(n_slab, 64u), 0u, false), 0u);
        rsp_slab.resize(cmd_slab.size(), 0xA5u);
        base.hist.assign(2u * kPro7GridCtas * kPro7RadixMaxBins + 1u, 0u);
        base.query.assign(decode_req_bytes(kMaxDecodeM) / sizeof(uint16_t), 0u); // as allocated by the sidecar
        base.st.d_query = base.query.data();
        base.fill_ctx();
        std::mt19937 rng(seed);
        for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
            EmuRig gen_rig(std::max(n_slab, 1u));
            fill_random(gen_rig, n_slab, rng);
            src_kv[l] = gen_rig.k4v2;
            std::uniform_real_distribution<float> scale(0.5f, 3.0f); // spread the logits: softmax must matter
            for (uint32_t i = 0; i < n_slab; ++i) {
                const uint16_t ks = pro7_f32_to_fp16(scale(rng)), vs = pro7_f32_to_fp16(scale(rng));
                std::memcpy(src_kv[l].data() + size_t{i} * kK4V2RowBytes + 192u, &ks, 2u);
                std::memcpy(src_kv[l].data() + size_t{i} * kK4V2RowBytes + 208u, &vs, 2u);
            }
            src_idx[l] = gen_rig.idx_i4;
            kv[l].assign(size_t{n_slab} * kK4V2RowBytes, 0xEEu);
            idx[l].assign(size_t{n_slab} * kIdxI4RowBytes, 0xEEu);
            if (n_slab) {
                base.st.d_repo_kv[l] = kv[l].data();
                base.st.d_repo_idx[l] = idx[l].data();
            }
        }
        if (n_slab) {
            base.st.d_repo_meta = &meta;
            base.st.repo_slab_tokens = n_slab;
            caps |= kPro7CapRepoSlab5L;
        }
        base.st.brain_caps_mask = caps;
        base.st.d_cur_cmd = &cmd;
        base.st.d_append_slab_host = app_slab.data();
    }

    bool host_accepts() const {
        return validate_cmd(cmd, cmd_slab.size(), app_slab.size(), pool, 1u, 0ull, caps, n_slab);
    }

    Out exec() {
        cmd.seq = ++seq;
        sign_cmd(cmd);
        std::fill(base.sh_raw.begin(), base.sh_raw.end(), 0xCDu); // LDS is never zeroed by hardware
        for (int c = 0; c < 60; ++c) {
            Pro7PollCtx& x = base.sh(c).ctx;
            std::memset(static_cast<void*>(&x), 0, sizeof(x));
            x.st = &base.st;
            x.d_qo_cmd_slab = cmd_slab.data();
            x.d_qo_rsp_slab = rsp_slab.data();
            x.d_append_slab = nullptr; // host-coherent append route
            x.qo_slab_bytes = cmd_slab.size();
            x.append_slab_bytes = app_slab.size();
            x.cur_num_slots = 1u;
            x.cur_slot_stride = pool;
            x.local_gen = gen;
        }
        g_emu_bar_cnt = base.bar_cnt.data();
        Out o;
        o.ok = run_fibers([&](int c) { pro7_exec_cmd(base.sh(c)); });
        if (!o.ok) {
            std::printf("    [emu] %s\n", pro7emu::g_fail_msg.c_str());
            return o;
        }
        const Pro7PollCtx& x0 = base.sh(0).ctx;
        for (int c = 1; c < 60; ++c) {
            const Pro7PollCtx& x = base.sh(c).ctx;
            o.ok = o.ok && x.local_gen == x0.local_gen && x.status == x0.status;
        }
        o.ok = o.ok && base.bar_cnt[0] == x0.local_gen * 60u && x0.local_gen > gen;
        o.barriers = x0.local_gen - gen;
        gen = x0.local_gen;
        o.status = static_cast<Pro7Status>(x0.status);
        o.bytes = x0.rsp_bytes;
        o.aux = x0.rsp_aux;
        o.reserved = x0.rsp_reserved;
        return o;
    }

    void set_ctl(Pro7RepoSlabOp op, uint32_t slab_id, uint32_t n) {
        cmd = Pro7CmdDesc{};
        cmd.opcode = static_cast<uint16_t>(Pro7Opcode::LiveMemKeyScan);
        cmd.flags = kCtlFlags;
        cmd.aux = static_cast<uint32_t>(op);
        cmd.step = slab_id;
        cmd.layer = kLayerAll;
        cmd.n_tokens = n;
    }
    // Payload = rows [first, first + n) of the layer's source image.
    void set_append(uint32_t slab_id, uint32_t qo, uint32_t first, uint32_t n) {
        set_ctl(Pro7RepoSlabOp::Append, slab_id, n);
        cmd.layer = qo;
        cmd.past_len = first;
        cmd.payload_offset = kOff;
        cmd.payload_bytes = static_cast<uint32_t>(append_payload_bytes(n, 0u, false));
        cmd.flags |= kPro7FlagCoherentAppend;
        if (!is_repo_slab_qo(qo) || uint64_t{first} + n > n_slab) return;
        AppendChunkHdr h{};
        h.n_tok = n;
        uint8_t* p = app_slab.data() + kOff;
        std::memcpy(p, &h, sizeof(h));
        p += sizeof(h);
        const uint32_t l = qo - kRepoSlabFirstQo;
        std::memcpy(p, src_kv[l].data() + size_t{first} * kK4V2RowBytes, size_t{n} * kK4V2RowBytes);
        p += align_up_u64(uint64_t{n} * kK4V2RowBytes, 64u);
        std::memcpy(p, src_idx[l].data() + size_t{first} * kIdxI4RowBytes, size_t{n} * kIdxI4RowBytes);
    }
    bool load_layer(uint32_t slab_id, uint32_t qo, uint32_t total) {
        for (uint32_t at = 0u, n = 1u; at < total; at += n, n = 1777u) { // uneven chunks
            n = std::min(n, total - at);
            set_append(slab_id, qo, at, n);
            const Out o = exec();
            if (!o.ok || o.status != Pro7Status::Ok || o.aux != at + n) return false;
        }
        return true;
    }
};

struct Scan {
    uint32_t M = 1u, qo = 3u, lo = 0u, len = 0u, topk = 64u;
    Spans    dead;
    bool     has_tomb = true;
    float    eta = 0.0f, beta = 0.0f, window_beta = 0.0f;
    uint32_t generation = 0u;
};

uint8_t* set_scan(SlabRig& r, const Scan& s, std::mt19937& rng) {
    const uint32_t flags = kScanFlags | (s.has_tomb ? kLiveMemFlagBcbdTombstone : 0u);
    r.cmd = Pro7CmdDesc{};
    r.cmd.opcode = static_cast<uint16_t>(Pro7Opcode::LiveMemSidebandLse);
    r.cmd.flags = flags;
    r.cmd.layer = s.qo;
    r.cmd.n_tokens = s.M;
    r.cmd.topk = static_cast<uint16_t>(s.topk);
    r.cmd.aux = s.generation;
    r.cmd.payload_offset = kOff;
    r.cmd.payload_bytes = static_cast<uint32_t>(repo_slab_scan_req_bytes(s.M, s.has_tomb));

    std::fill(r.cmd_slab.begin(), r.cmd_slab.end(), 0u);
    std::fill(r.rsp_slab.begin(), r.rsp_slab.end(), 0xA5u);
    uint8_t* p = r.cmd_slab.data() + kOff;
    Pro7LiveMemAttnReqHdr h{};
    h.n_tokens = s.M;
    h.n_cards = 1u;
    h.total_card_tokens = s.topk;
    h.layer_qo = s.qo;
    h.flags = flags;
    h.eta = s.eta;
    h.beta_bias = s.beta;
    h.n_tombstone_spans = static_cast<uint32_t>(s.dead.size());
    h.kv_flags = kPro7FlagEden;
    h.checksum = splitmix64_hash_56b(&h);
    std::memcpy(p, &h, sizeof(h));
    const Pro7LiveMemCardSpan w{s.lo, s.len, kLiveMemFlagBosStripped, s.window_beta};
    std::memcpy(p + sizeof(h), &w, sizeof(w));
    uint8_t* q = p + sizeof(h) + kLiveMemMaxTopKCards * sizeof(Pro7LiveMemCardSpan);
    if (s.has_tomb) {
        Pro7BcbdTombstoneOverlay ov{};
        for (size_t i = 0; i < s.dead.size(); ++i) ov.spans[i] = s.dead[i];
        std::memcpy(q, &ov, sizeof(ov));
        q += sizeof(ov);
    }
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    auto* q16 = reinterpret_cast<uint16_t*>(q);
    const size_t n16 = size_t{s.M} * (kQHeads * kHeadDim + kIdxHeads * kIdxDim);
    for (size_t i = 0; i < n16; ++i) q16[i] = pro7_f32_to_fp16(d(rng));
    auto* wp = reinterpret_cast<float*>(q16 + n16);
    for (uint32_t i = 0; i < s.M * kIdxHeads; ++i) wp[i] = 1.5f * d(rng);
    return q;
}

struct Tally {
    uint32_t runs = 0u, stranded = 0u, bad_ids = 0u, dead_ids = 0u, bad_meta = 0u, canary = 0u;
    double   o_err = 0.0, lse_err = 0.0;
};

// Runs one scan and checks it against an integer key reference and an FP64 attention reference.
Out check_scan(SlabRig& r, const Scan& s, std::mt19937& rng, Tally& t) {
    const uint8_t* q = set_scan(r, s, rng);
    CHECK((r.cmd.seq = 1u, sign_cmd(r.cmd), r.host_accepts()));
    const Out o = r.exec();
    ++t.runs;
    if (!o.ok || o.status != Pro7Status::Ok) { ++t.stranded; return o; }

    const uint32_t hi = s.lo + s.len, l = s.qo - kRepoSlabFirstQo;
    std::vector<uint8_t> is_dead(r.n_slab, 0u);
    for (const auto& sp : s.dead)
        for (uint32_t i = sp.start_tok; i < std::min(sp.end_tok, r.n_slab); ++i) is_dead[i] = 1u;
    uint32_t live = 0u;
    for (uint32_t i = s.lo; i < hi; ++i) live += !is_dead[i];
    const uint32_t k = std::min(s.topk, live);
    t.bad_meta += o.aux != k || o.reserved != r.meta.generation || o.bytes != repo_slab_scan_rsp_bytes(s.M);

    const auto* attn = reinterpret_cast<const float*>(r.rsp_slab.data() + kOff);
    const float* lse = attn + size_t{s.M} * kQHeads * kHeadDim;
    for (size_t i = 0; i < kOff; ++i) t.canary += r.rsp_slab[i] != 0xA5u;
    for (size_t i = kOff + repo_slab_scan_rsp_bytes(s.M); i < r.rsp_slab.size(); ++i) t.canary += r.rsp_slab[i] != 0xA5u;

    if (k == 0u) {
        for (size_t i = 0; i < size_t{s.M} * kQHeads * kHeadDim; ++i) t.bad_ids += attn[i] != 0.0f;
        for (uint32_t i = 0; i < s.M * kQHeads; ++i) t.bad_ids += !(std::isinf(lse[i]) && lse[i] < 0.0f);
        return o;
    }

    EmuRig ref(hi);
    ref.M = s.M; ref.past = hi; ref.hot = s.lo; ref.causal = false;
    ref.idx_i4.assign(r.src_idx[l].begin(), r.src_idx[l].begin() + size_t{hi} * kIdxI4RowBytes);
    const auto* q16 = reinterpret_cast<const uint16_t*>(q);
    const size_t n16 = size_t{s.M} * (kQHeads * kHeadDim + kIdxHeads * kIdxDim);
    std::copy_n(q16, n16, ref.query.begin());
    std::copy_n(reinterpret_cast<const float*>(q16 + n16), s.M * kIdxHeads, ref.wproj.begin());
    std::vector<std::vector<uint32_t>> keys;
    ref_scan_keys(ref, keys);

    const auto rk = ekv::make_rademacher_signs(s.qo, ekv::kRoleKey);
    const auto rv = ekv::make_rademacher_signs(s.qo, ekv::kRoleValue);
    const double shift = double(s.beta) - double(s.eta) + double(s.window_beta);
    for (uint32_t m = 0; m < s.M; ++m) {
        for (uint32_t j = 0; j < s.len; ++j) keys[m][j] = is_dead[s.lo + j] ? 0u : std::max(keys[m][j], 1u);
        std::vector<int32_t> want;
        if (s.len <= k) for (uint32_t j = 0; j < s.len; ++j) want.push_back(static_cast<int32_t>(s.lo + j));
        else want = ref_topk(keys[m], k, s.lo);
        const int32_t* got = r.base.ids.data() + size_t{m} * kMaxTopK;
        for (uint32_t i = 0; i < k; ++i) {
            t.bad_ids += got[i] != want[i];
            t.dead_ids += got[i] < 0 || uint32_t(got[i]) >= r.n_slab || is_dead[uint32_t(got[i])];
        }
        std::vector<std::array<float, 256>> kf(k), vf(k);
        for (uint32_t i = 0; i < k; ++i) {
            const uint8_t* row = r.src_kv[l].data() + size_t(want[i]) * kK4V2RowBytes;
            uint16_t ks, vs;
            std::memcpy(&ks, row + 192, 2);
            std::memcpy(&vs, row + 208, 2);
            ekv::unpack_k4(row, ks, rk, kf[i].data());
            ekv::unpack_v2(row + 128, vs, rv, vf[i].data());
        }
        for (uint32_t h = 0; h < kQHeads; ++h) {
            std::vector<double> a(k);
            double top = -1e300, sum = 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                double dot = 0.0;
                for (uint32_t d = 0; d < kHeadDim; ++d)
                    dot += double(pro7_fp16_to_f32(q16[(size_t{m} * kQHeads + h) * kHeadDim + d])) * double(kf[i][d]);
                a[i] = dot / 16.0;
                top = std::max(top, a[i]);
            }
            std::array<double, 256> out{};
            for (uint32_t i = 0; i < k; ++i) {
                const double w = std::exp(a[i] - top);
                sum += w;
                for (uint32_t d = 0; d < kHeadDim; ++d) out[d] += w * double(vf[i][d]);
            }
            const float* go = attn + (size_t{m} * kQHeads + h) * kHeadDim;
            for (uint32_t d = 0; d < kHeadDim; ++d) t.o_err = std::max(t.o_err, std::fabs(double(go[d]) - out[d] / sum));
            const double err = std::fabs(double(lse[m * kQHeads + h]) - (top + std::log(sum) + shift));
            t.lse_err = std::isfinite(err) ? std::max(t.lse_err, err) : 1e30;
        }
    }
    return o;
}

void report(const char* name, const Tally& t) {
    std::printf("  w121b %-22s runs=%u stranded_or_failed=%u id_mismatch=%u dead_selected=%u meta=%u canary=%u "
                "max_o_err=%.2e max_lse_err=%.2e\n",
                name, t.runs, t.stranded, t.bad_ids, t.dead_ids, t.bad_meta, t.canary, t.o_err, t.lse_err);
    CHECK(t.runs > 0u);
    CHECK(t.stranded == 0u);
    CHECK(t.bad_ids == 0u);
    CHECK(t.dead_ids == 0u);
    CHECK(t.bad_meta == 0u);
    CHECK(t.canary == 0u);
    CHECK(t.o_err < 1.0e-5);
    CHECK(t.lse_err < 1.0e-4);
}

// n disjoint spans (n = 0 allowed) killing about `density` of [0, total), cut at random positions.
Spans random_spans(uint32_t total, uint32_t n, double density, std::mt19937& rng) {
    Spans v;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = uint64_t{total} * i / n, b = uint64_t{total} * (i + 1u) / n;
        const uint32_t w = std::clamp<uint32_t>(uint32_t(density * (b - a)), 1u, b - a);
        const uint32_t s = a + uint32_t(rng() % (b - a - w + 1u));
        v.push_back({s, s + w});
    }
    return v;
}

// ------------------------------------------------------------------ 1. carve-out arithmetic
void test_carveout() {
    const auto def = Pro7Hbm2ArenaLayout::build_max_fit();
    CHECK(def.ok && def.max_tokens == 6'201'031ull);
    CHECK(def.aligned_total_bytes == 16'642'996'992ull && def.free_bytes == 1'280ull); // cf400f4 preflight
    CHECK(((def.max_tokens / kMaxPro7Slots) & ~63ull) == 1'550'208ull);
    CHECK(def.repo_slab_tokens == 0u && def.bytes_repo_kv == 0u && def.bytes_repo_idx == 0u);

    for (const uint64_t n : {1ull, 63ull, 500'000ull, 1'000'000ull}) {
        Pro7ArenaConfig cfg;
        cfg.repo_slab_tokens = n;
        const auto a = Pro7Hbm2ArenaLayout::build_max_fit(cfg);
        CHECK(a.ok && a.repo_slab_tokens == n && a.max_tokens >= n && a.max_tokens <= def.max_tokens);
        CHECK(!Pro7Hbm2ArenaLayout::build(a.max_tokens + 1ull, cfg).ok);
        CHECK(a.aligned_total_bytes <= kArenaBytes && kArenaBytes <= (16ull << 30));
        CHECK(a.aligned_total_bytes + a.free_bytes == kArenaBytes);
        CHECK(a.bytes_repo_kv + a.bytes_repo_idx == repo_slab_bytes(n));
        CHECK(repo_slab_bytes(n) >= 5ull * 312ull * n && repo_slab_bytes(n) < 5ull * 312ull * n + 10ull * 256ull);

        std::vector<std::pair<uint64_t, uint64_t>> regions; // every session region, then each slab bank
        for (uint32_t l = 0; l < kDsaLayers; ++l) {
            regions.push_back({a.layer_k4v2_off(l), a.max_tokens * kK4V2RowBytes});
            regions.push_back({a.layer_idx_off(l), a.max_tokens * kIdxI4RowBytes});
        }
        regions.push_back({a.off_workspace, a.bytes_workspace});
        uint64_t session_end = 0u;
        for (const auto& [off, len] : regions) session_end = std::max(session_end, off + len);
        for (uint32_t qo = 3u; qo <= 7u; ++qo) {
            CHECK(a.repo_kv_off(qo) >= session_end && a.repo_idx_off(qo) >= session_end);
            CHECK(a.repo_kv_off(qo) % 256u == 0u && a.repo_idx_off(qo) % 256u == 0u);
            regions.push_back({a.repo_kv_off(qo), n * kK4V2RowBytes});
            regions.push_back({a.repo_idx_off(qo), n * kIdxI4RowBytes});
        }
        std::sort(regions.begin(), regions.end());
        for (size_t i = 0; i < regions.size(); ++i) {
            const uint64_t end = regions[i].first + regions[i].second;
            CHECK(end <= (i + 1u < regions.size() ? regions[i + 1u].first : kArenaBytes));
        }
        // Workspace still holds the M = 8 score rows of the session pool and thus of any slab window.
        CHECK(a.bytes_workspace >= uint64_t{kMaxDecodeM} * a.max_tokens * sizeof(uint32_t));
        std::printf("  w121b carve-out N=%-8llu slab=%llu B (%.4f GiB) session_tokens=%llu slot_stride=%llu free=%llu B\n",
                    (unsigned long long)n, (unsigned long long)repo_slab_bytes(n),
                    double(repo_slab_bytes(n)) / double(1ull << 30), (unsigned long long)a.max_tokens,
                    (unsigned long long)((a.max_tokens / kMaxPro7Slots) & ~63ull), (unsigned long long)a.free_bytes);
    }
    for (const uint64_t n : {uint64_t{5'000'000}, uint64_t{kMaxRepoSlabTokens + 1u}, ~uint64_t{0}}) { // longer than the pool left over
        Pro7ArenaConfig cfg;
        cfg.repo_slab_tokens = n;
        CHECK(!Pro7Hbm2ArenaLayout::build_max_fit(cfg).ok);
    }
    Pro7ArenaConfig cfg;
    cfg.repo_slab_tokens = 1001u;
    CHECK(!Pro7Hbm2ArenaLayout::build(1000u, cfg).ok && Pro7Hbm2ArenaLayout::build(1001u, cfg).ok);
}

// ------------------------------------------------------------------ 2. default 0 rejects cleanly
void test_default_off() {
    SlabRig r(0u, 512u, 1u);
    std::mt19937 rng(2u);
    auto rejected = [&] {
        r.cmd.seq = 1u;
        sign_cmd(r.cmd);
        CHECK(!r.host_accepts());
        const Out o = r.exec(); // the kernel must also reject it on its own
        CHECK(o.ok && o.status == Pro7Status::BadDesc && o.bytes == 0u && o.barriers == 1u);
    };
    r.set_ctl(Pro7RepoSlabOp::Mount, 7u, 1u); rejected();
    r.set_append(7u, 3u, 0u, 1u); rejected();
    r.set_ctl(Pro7RepoSlabOp::Clear, 7u, 0u); rejected();
    Scan s;
    s.len = 64u;
    set_scan(r, s, rng); rejected();
    CHECK(std::all_of(r.rsp_slab.begin(), r.rsp_slab.end(), [](uint8_t b) { return b == 0xA5u; }));
}

// ------------------------------------------------------------------ 3. mount / append / clear
void test_control() {
    constexpr uint32_t N = 2000u, kUse = 1900u;
    SlabRig r(N, 2100u, 3u);
    std::mt19937 rng(4u);
    auto expect = [&](Pro7Status st, bool host_ok) {
        r.cmd.seq = 1u;
        sign_cmd(r.cmd);
        CHECK(r.host_accepts() == host_ok);
        const Pro7RepoSlabMeta before = r.meta;
        const Out o = r.exec();
        CHECK(o.ok && o.status == st);
        if (st != Pro7Status::Ok) CHECK(std::memcmp(&before, &r.meta, sizeof(before)) == 0);
        return o;
    };
    Scan s;
    s.len = 64u;
    set_scan(r, s, rng);
    expect(Pro7Status::OverflowFallback, true); // nothing mounted yet
    r.set_append(7u, 3u, 0u, 8u);
    expect(Pro7Status::BadDesc, true); // append without a mount

    for (const uint32_t n : {0u, N + 1u}) { r.set_ctl(Pro7RepoSlabOp::Mount, 7u, n); expect(Pro7Status::BadDesc, false); }
    r.set_ctl(Pro7RepoSlabOp::Mount, 0u, kUse); expect(Pro7Status::BadDesc, false);
    r.set_ctl(static_cast<Pro7RepoSlabOp>(4u), 7u, kUse); expect(Pro7Status::BadDesc, false);
    r.set_ctl(Pro7RepoSlabOp::Mount, 7u, kUse); r.cmd.flags &= ~kLiveMemFlagBosStripped; expect(Pro7Status::BadDesc, false);

    r.set_ctl(Pro7RepoSlabOp::Mount, 7u, kUse);
    const Out m = expect(Pro7Status::Ok, true);
    CHECK(m.aux == N && m.reserved == 1u && r.meta.slab_id == 7u && r.meta.num_tokens == kUse);
    CHECK(r.meta.valid_layers_mask == 0u);

    for (const uint32_t qo : {0u, 1u, 2u, 8u, 255u}) { r.set_append(7u, qo, 0u, 8u); expect(Pro7Status::BadDesc, false); }
    r.set_append(7u, 3u, 0u, 0u); expect(Pro7Status::BadDesc, false);
    r.set_append(7u, 3u, N - 4u, 8u); expect(Pro7Status::BadDesc, false);     // beyond the carve-out
    r.set_append(7u, 3u, 0xFFFFFFF8u, 16u); expect(Pro7Status::BadDesc, false); // u32 wrap
    r.set_append(7u, 3u, 0u, kUse + 1u); expect(Pro7Status::OobSeq, true);    // beyond the mounted slab
    r.set_append(7u, 3u, 1u, 8u); expect(Pro7Status::OobSeq, true);           // gap
    r.set_append(8u, 3u, 0u, 8u); expect(Pro7Status::BadDesc, true);          // other slab id
    r.set_append(7u, 3u, 0u, 8u); r.cmd.payload_bytes -= 64u; expect(Pro7Status::BadDesc, false);
    r.set_append(7u, 3u, 0u, 8u); r.app_slab[kOff] = 9u; expect(Pro7Status::BadDesc, true); // chunk header lies
    for (uint32_t l = 0; l < kRepoSlabLayers; ++l)
        CHECK(std::all_of(r.kv[l].begin(), r.kv[l].end(), [](uint8_t b) { return b == 0xEEu; }));

    for (uint32_t qo = 3u; qo <= 7u; ++qo) {
        set_scan(r, [&] { Scan x; x.qo = qo; x.len = 64u; return x; }(), rng);
        expect(Pro7Status::OverflowFallback, true); // not resident until the last row landed
        CHECK(r.load_layer(7u, qo, kUse));
        CHECK(r.meta.valid_layers_mask == (((2u << qo) - 1u) & kRepoSlabLayerMask));
    }
    CHECK(r.meta.valid_layers_mask == 0xF8u);
    for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
        CHECK(std::memcmp(r.kv[l].data(), r.src_kv[l].data(), size_t{kUse} * kK4V2RowBytes) == 0);
        CHECK(std::memcmp(r.idx[l].data(), r.src_idx[l].data(), size_t{kUse} * kIdxI4RowBytes) == 0);
        CHECK(std::all_of(r.kv[l].begin() + size_t{kUse} * kK4V2RowBytes, r.kv[l].end(), [](uint8_t b) { return b == 0xEEu; }));
    }

    // Scan rejections.
    auto scan = [&](auto edit, Pro7Status st, bool host_ok) {
        Scan x;
        x.len = 256u;
        x.dead = {{10u, 20u}, {30u, 40u}};
        edit(x);
        set_scan(r, x, rng);
        expect(st, host_ok);
        CHECK(std::all_of(r.rsp_slab.begin(), r.rsp_slab.end(), [](uint8_t b) { return b == 0xA5u; }));
    };
    scan([](Scan& x) { x.qo = 2u; }, Pro7Status::BadDesc, false);
    scan([](Scan& x) { x.topk = 0u; }, Pro7Status::BadDesc, false);
    scan([](Scan& x) { x.topk = kMaxTopK + 1u; }, Pro7Status::BadDesc, false);
    scan([](Scan& x) { x.generation = 99u; }, Pro7Status::OverflowFallback, true);
    scan([](Scan& x) { x.lo = kUse - 255u; }, Pro7Status::OobSeq, true);
    scan([](Scan& x) { x.lo = 0xFFFFFFF0u; }, Pro7Status::OobSeq, true);
    scan([](Scan& x) { x.dead = {{10u, 20u}, {19u, 40u}}; }, Pro7Status::BadDesc, true); // overlapping
    scan([](Scan& x) { x.dead = {{30u, 40u}, {10u, 20u}}; }, Pro7Status::BadDesc, true); // unsorted
    scan([](Scan& x) { x.dead = {{10u, 10u}}; }, Pro7Status::BadDesc, true);             // empty span
    scan([](Scan& x) { x.beta = std::numeric_limits<float>::quiet_NaN(); }, Pro7Status::BadDesc, true);
    scan([](Scan& x) { x.window_beta = std::numeric_limits<float>::infinity(); }, Pro7Status::BadDesc, true);
    set_scan(r, s, rng);
    r.cmd_slab[kOff + 4u] ^= 1u; // header no longer matches its checksum
    expect(Pro7Status::BadDesc, true);

    // Remount drops residency: rows of the old slab stay unreachable until rewritten.
    r.set_ctl(Pro7RepoSlabOp::Mount, 9u, 100u); CHECK(expect(Pro7Status::Ok, true).reserved == 2u);
    set_scan(r, s, rng); expect(Pro7Status::OverflowFallback, true);
    CHECK(r.load_layer(9u, 3u, 100u));
    Tally t;
    s.generation = 2u;
    s.len = 100u;
    check_scan(r, s, rng, t);
    report("remounted slab", t);
    r.set_ctl(Pro7RepoSlabOp::Clear, 9u, 0u); CHECK(expect(Pro7Status::Ok, true).reserved == 3u);
    CHECK(r.meta.slab_id == 0u && r.meta.num_tokens == 0u && r.meta.valid_layers_mask == 0u);
    s.generation = 0u;
    set_scan(r, s, rng); expect(Pro7Status::OverflowFallback, true);
}

// ------------------------------------------------------------------ 4. tombstone masking + symmetry
constexpr uint32_t N = 6001u; // tokens of the shared scan rig

void test_scan_shapes(SlabRig& r) {
    std::mt19937 rng(6u);
    Tally shape;
    for (uint32_t M = 1u; M <= kMaxDecodeM; ++M) { // all layers and row counts, unaligned windows, biases
        Scan s;
        s.M = M; s.qo = 3u + M % 5u; s.lo = 37u * M; s.len = 3000u + 131u * M; s.topk = 40u + M;
        s.eta = 0.25f; s.beta = -1.2f; s.window_beta = 0.125f * float(M);
        s.has_tomb = (M & 1u) != 0u;
        if (s.has_tomb) s.dead = random_spans(N, 2u * M, 0.3, rng);
        check_scan(r, s, rng, shape);
    }
    report("M=1..8, layers 3..7", shape);
}

void test_scan_spans(SlabRig& r) {
    std::mt19937 rng(7u);
    Tally tomb;
    uint32_t barriers = 0u, asymmetric = 0u;
    for (const uint32_t n : {0u, 1u, 32u, 64u}) {
        for (const double density : {0.02, 0.5, 0.97}) {
            Scan s;
            s.M = 2u; s.len = N; s.topk = 64u; s.qo = 3u + n % 5u;
            s.dead = random_spans(N, n, density, rng);
            const Out o = check_scan(r, s, rng, tomb);
            if (!barriers) barriers = o.barriers;
            asymmetric += o.barriers != barriers; // same shape -> same barrier count at every density
        }
    }
    report("0/1/32/64 spans", tomb);
    CHECK(asymmetric == 0u);
}

void test_scan_edges(SlabRig& r) {
    std::mt19937 rng(11u);
    Tally edge;
    const std::vector<Spans> cases = {
        {{64u, 128u}},                                       // exactly one block
        {{63u, 129u}}, {{65u, 127u}},                        // one row outside / inside the block
        {{0u, 1u}}, {{N - 1u, N}},                           // first / last row
        {{64u, 128u}, {128u, 192u}, {192u, 193u}},           // adjacent spans
        {{0u, 3840u}},                                       // CTAs 0..14 dead on their first blocks
        {{0u, 64u}, {65u, N}},                               // a single survivor
        {{1u, 64u}, {128u, N - 1u}},                         // survivors at both ends and one block
        {{1000u, N + 5000u}},                                // span past the slab end
    };
    for (const auto& c : cases) {
        for (const uint32_t topk : {1u, 50u}) {
            Scan s;
            s.M = 3u; s.len = N; s.topk = topk; s.dead = c; s.qo = 7u;
            check_scan(r, s, rng, edge);
        }
    }
    for (const uint32_t len : {1u, 49u, 50u, 51u}) { // around len == topk, where select is skipped
        for (const bool kill : {false, true}) {
            Scan s;
            s.lo = 100u; s.len = len; s.topk = 50u;
            if (kill) s.dead = {{100u, 101u}};
            check_scan(r, s, rng, edge);
        }
    }
    report("boundaries", edge);
}

void test_scan_random(SlabRig& r, uint32_t seed) {
    std::mt19937 rng(seed);
    Tally dens;
    for (uint32_t i = 0; i < 20u; ++i) {
        Scan s;
        s.M = 1u + rng() % 4u; s.qo = 3u + rng() % 5u; s.topk = 1u + rng() % 96u;
        s.lo = rng() % 3000u; s.len = 1u + rng() % (N - s.lo);
        s.dead = random_spans(N, rng() % 65u, double(rng() % 101u) / 100.0, rng);
        check_scan(r, s, rng, dens);
    }
    report("random densities", dens);
}

// ------------------------------------------------------------------ 5. empty result = merge identity
void test_empty_identity(SlabRig& r) {
    std::mt19937 rng(8u);
    Tally t;
    Spans full64;
    for (uint32_t i = 0; i < 64u; ++i) full64.push_back({i * 90u, i == 63u ? N : (i + 1u) * 90u});
    const std::vector<Scan> empties = {
        {.M = 8u, .len = 6001u, .dead = {{0u, 6001u}}},
        {.M = 1u, .len = 6001u, .dead = {{0u, 3000u}, {3000u, 6001u}}},
        {.M = 2u, .qo = 7u, .lo = 500u, .len = 200u, .dead = {{400u, 800u}}, .eta = 0.5f, .beta = 3.0f},
        {.M = 1u, .len = 0u, .dead = {}},
    };
    for (const Scan& s : empties) {
        const Out o = check_scan(r, s, rng, t);
        CHECK(o.aux == 0u);
        const size_t rows = size_t{s.M} * kQHeads;
        const auto* ra = reinterpret_cast<const float*>(r.rsp_slab.data() + kOff);
        const float* rl = ra + rows * kHeadDim;
        std::vector<float> la(rows * kHeadDim), ll(rows), oa(rows * kHeadDim), ol(rows);
        for (float& x : la) x = float(rng() % 1000u) * 1e-3f - 0.5f;
        for (float& x : ll) x = float(rng() % 1000u) * 1e-2f;
        rs::merge_sideband_lse_f32(la.data(), ll.data(), ra, rl, oa.data(), ol.data(), rows, kHeadDim);
        CHECK(std::memcmp(la.data(), oa.data(), la.size() * 4u) == 0);
        CHECK(std::memcmp(ll.data(), ol.data(), ll.size() * 4u) == 0);
    }
    {
        Scan s; // the 64-span overlay with no live row
        s.len = 6001u;
        s.dead = full64;
        CHECK(check_scan(r, s, rng, t).aux == 0u);
    }
    report("empty -> -inf identity", t);
}

// ------------------------------------------------------------------ 6. NaN keys never lose to dead rows
void test_nan_scores() {
    constexpr uint32_t N = 1024u;
    SlabRig r(N, N, 9u);
    std::mt19937 rng(10u);
    for (uint32_t i = 0; i < N; i += 2u) { // NaN index scale: NaN or zero score depending on fmax
        r.src_idx[0][size_t{i} * 72u + 64u] = 0x00u;
        r.src_idx[0][size_t{i} * 72u + 65u] = 0x7Eu;
    }
    r.set_ctl(Pro7RepoSlabOp::Mount, 1u, N);
    CHECK(r.exec().status == Pro7Status::Ok);
    CHECK(r.load_layer(1u, 3u, N));
    Scan s;
    s.M = 2u; s.len = N; s.topk = 600u; s.dead = {{0u, 500u}}; // 524 live rows, all must be selected
    uint8_t* q = set_scan(r, s, rng);
    // NaN projection weights make every score NaN.
    auto* w = reinterpret_cast<float*>(q + size_t{s.M} * (kQHeads * kHeadDim + kIdxHeads * kIdxDim) * 2u);
    for (uint32_t i = 0; i < s.M * kIdxHeads; ++i) w[i] = std::numeric_limits<float>::quiet_NaN();
    const Out o = r.exec();
    CHECK(o.ok && o.status == Pro7Status::Ok && o.aux == 524u);
    uint32_t bad = 0u;
    for (uint32_t m = 0; m < s.M; ++m)
        for (uint32_t i = 0; i < 524u; ++i) bad += r.base.ids[size_t{m} * kMaxTopK + i] != int32_t(500u + i);
    CHECK(bad == 0u);
}

// ------------------------------------------------------------------ 7. legacy card mode (no new flag)
void test_legacy_cards(SlabRig& r) {
    std::mt19937 rng(12u);
    auto legacy = [&](SlabRig& x, uint32_t qo) {
        Scan s;
        s.M = 2u; s.qo = qo; s.lo = 300u; s.len = 200u; s.topk = 200u; s.dead = {{310u, 350u}};
        set_scan(x, s, rng);
        auto* h = reinterpret_cast<Pro7LiveMemAttnReqHdr*>(x.cmd_slab.data() + kOff);
        x.cmd.flags &= ~kLiveMemFlagRepoSlabScan;
        h->flags = x.cmd.flags;
        h->checksum = splitmix64_hash_56b(h);
        x.cmd.seq = 1u;
        sign_cmd(x.cmd);
        CHECK(x.host_accepts());
        return x.exec();
    };
    // Same rows through both modes: the card path returns the FP16-rounded scan result.
    std::mt19937 save = rng;
    const Out a = legacy(r, 5u);
    CHECK(a.ok && a.status == Pro7Status::Ok);
    const auto* a16 = reinterpret_cast<const uint16_t*>(r.rsp_slab.data() + kOff);
    std::vector<uint16_t> card(a16, a16 + 2u * kQHeads * kHeadDim);
    rng = save;
    Scan s;
    s.M = 2u; s.qo = 5u; s.lo = 300u; s.len = 200u; s.topk = 200u; s.dead = {{310u, 350u}};
    Tally t;
    check_scan(r, s, rng, t);
    report("legacy/scan agreement", t);
    const auto* a32 = reinterpret_cast<const float*>(r.rsp_slab.data() + kOff);
    double rel = 0.0; // |card - scan| beyond one FP16 ulp of the value
    uint32_t diff = 0u;
    for (size_t i = 0; i < card.size(); ++i) {
        const double x = pro7_fp16_to_f32(card[i]), y = a32[i];
        diff += card[i] != pro7_f32_to_fp16(a32[i]);
        rel = std::max(rel, std::fabs(x - y) / std::max(std::fabs(y), 6.2e-5));
    }
    std::printf("  w121b legacy card path vs scan: %u/%zu FP16 words differ, max relative error %.2e\n", diff, card.size(), rel);
    CHECK(rel < 2.0e-3);

    // Carved but not resident: fall back, never read the session KV.
    SlabRig empty(600u, 600u, 13u);
    CHECK(legacy(empty, 5u).status == Pro7Status::OverflowFallback);
    // Not carved: unchanged cf400f4 behaviour (session KV bank).
    SlabRig off(0u, 600u, 14u);
    const Out c = legacy(off, 5u);
    CHECK(c.ok && c.status == Pro7Status::Ok && c.bytes == decode_rsp_bytes(2u));
}

// ------------------------------------------------------------------ 8. the harness sees asymmetry
void test_negative_control() {
    EmuRig r(64u);
    r.fill_ctx();
    const bool ok = run_fibers([&](int c) {
        uint32_t g = 0u;
        pro7_grid_barrier(r.st.d_bar_cnt, g);
        if (c % 2 == 0) pro7_grid_barrier(r.st.d_bar_cnt, g); // density-dependent extra barrier
    });
    CHECK(!ok);
    std::printf("  w121b negative control: 30 of 60 CTAs run one extra barrier -> %s\n", ok ? "MISSED" : "deadlock detected");
}
} // namespace

// Parts are independent; "test_... 3 5" runs only those, no argument runs all of them.
int main(int argc, char** argv) {
    const auto on = [&](int part) {
        for (int i = 1; i < argc; ++i) if (std::atoi(argv[i]) == part) return true;
        return argc < 2;
    };
    const auto with_slab = [](const std::function<void(SlabRig&)>& body) {
        SlabRig r(N, 6200u, 5u);
        r.set_ctl(Pro7RepoSlabOp::Mount, 42u, N);
        CHECK(r.exec().status == Pro7Status::Ok);
        for (uint32_t qo = 3u; qo <= 7u; ++qo) CHECK(r.load_layer(42u, qo, N));
        CHECK(r.meta.valid_layers_mask == kRepoSlabLayerMask);
        body(r);
    };
    if (on(1)) { test_carveout(); test_default_off(); test_nan_scores(); test_negative_control(); }
    if (on(2)) test_control();
    if (on(3)) with_slab(test_scan_shapes);
    if (on(4)) with_slab(test_scan_spans);
    if (on(5)) with_slab(test_scan_edges);
    if (on(6)) with_slab([](SlabRig& r) { test_scan_random(r, 21u); });
    if (on(7)) with_slab([](SlabRig& r) { test_scan_random(r, 22u); });
    if (on(8)) with_slab([](SlabRig& r) { test_empty_identity(r); test_legacy_cards(r); });
    std::printf("test_w121_b_pro7_5l_slab_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}
