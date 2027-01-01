// Wave-123 B: 5L Repo-KV slab producer and POST /ingest, end to end without a GPU or a server.
//
// The peer behind the POSIX SHM rings is the sidecar's own pro7_exec_cmd (Op 17 unpacker, Op 18 scan)
// on the 60-CTA fiber emulator of test_pro7_sidecar_cpu.cpp, not a re-implementation. Rows come from a
// synthetic engine pool with the production 256 B KV stride. The prefill itself is not exercised here.
#define main w114_main
#include "../pro7_sidecar/test_pro7_sidecar_cpu.cpp"
#undef main
#include "nemochonk_repo_kv_slab_5l_ingest_http.hpp"
#include "nemochonk_repo_kv_slab_5l_wiring.hpp"

// One use-after-return fake stack per fiber would cost gigabytes; all other ASan checks stay on.
extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=0"; }

namespace {
namespace ipc = hf::nemochonk::pro7_ipc;
namespace r5 = hf::nemochonk::repo_kv_slab_5l;
namespace h5 = hf::nemochonk::repo_kv_slab_5l::http;
namespace ekv = hf::nemochonk::eden_kv;
using L = Pro7ShmLayout;

constexpr uint32_t kN = 9000u;
constexpr int64_t kBos = 1, kVocab = 131072;
constexpr size_t kStride = 256u; // engine KV row stride
constexpr uint8_t kPad = 0xDBu;

enum class Fault { None, Reject, Generation, Dead };

// Engine-side KV and index rows of the five late layers.
struct Pool {
    std::array<std::vector<uint8_t>, kRepoSlabLayers> kv, kv240, idx;
    explicit Pool(uint32_t seed) {
        std::mt19937 rng(seed);
        for (uint32_t l = 0; l < kRepoSlabLayers; ++l) {
            EmuRig gen(kN);
            fill_random(gen, kN, rng);
            std::uniform_real_distribution<float> scale(0.5f, 3.0f); // spread the logits
            for (uint32_t t = 0; t < kN; ++t) {
                // dsa_kv_quant_store_k4v2_eden_d256_kernel repeats each FP16 scale over its 16 B lane.
                const uint16_t ks = pro7_f32_to_fp16(scale(rng)), vs = pro7_f32_to_fp16(scale(rng));
                for (uint32_t g = 0; g < 8u; ++g) {
                    std::memcpy(gen.k4v2.data() + size_t{t} * 240u + 192u + 2u * g, &ks, 2u);
                    std::memcpy(gen.k4v2.data() + size_t{t} * 240u + 208u + 2u * g, &vs, 2u);
                }
            }
            kv[l].assign(size_t{kN} * kStride, kPad);
            for (uint32_t t = 0; t < kN; ++t)
                std::memcpy(kv[l].data() + t * kStride, gen.k4v2.data() + size_t{t} * 240u, 240u);
            kv240[l] = std::move(gen.k4v2);
            idx[l] = std::move(gen.idx_i4);
        }
    }
    bool read(uint32_t qo, uint32_t start, uint32_t rows, uint8_t* k, uint8_t* i) const {
        const uint32_t l = qo - kRepoSlabFirstQo;
        std::memcpy(i, idx[l].data() + size_t{start} * 72u, size_t{rows} * 72u);
        return r5::pack_k4v2_rows(k, kv[l].data() + size_t{start} * kStride, kStride, rows);
    }
};

struct Append { uint32_t layer, start, rows; };

// SHM peer running the real gfx906 command handler. The slab arrays are separate for ASan redzones.
struct Sidecar {
    char path[32] = "/dev/shm/w123b-XXXXXX";
    uint8_t* base = nullptr;
    Pro7ShmHeader* hdr = nullptr;
    EmuRig rig{kN};
    std::array<std::vector<uint8_t>, kRepoSlabLayers> kv, idx;
    Pro7RepoSlabMeta meta{};
    std::vector<uint8_t> cmd_slab, rsp_slab, app_slab;
    alignas(64) Pro7CmdDesc cmd{};
    uint32_t gen = 0u, caps = 0u;
    std::vector<Append> appends;     // read only while the client is idle
    Fault fault = Fault::None;
    size_t fault_at = 0u;
    uint32_t session_cmds = 0u;
    std::atomic<bool> stop{false};
    std::thread worker;

    explicit Sidecar(bool capable) {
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
        caps = kPro7CapLiveMem | (capable ? kPro7CapRepoSlab5L : 0u);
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
        const auto op = static_cast<Pro7Opcode>(c.opcode);
        if (op == Pro7Opcode::PingRttBench) {
            r.aux = c.aux;
            r.payload_bytes = c.payload_bytes;
            return true;
        }
        if (!is_repo_slab_ctl(c) && !is_repo_slab_scan(c)) {
            ++session_cmds;
            return true;
        }
        const bool append = is_repo_slab_append(c);
        if (append && appends.size() == fault_at && fault != Fault::None) {
            if (fault == Fault::Dead) { hdr->ready_flag.store(0); return false; }
            if (fault == Fault::Reject) { r.status = static_cast<uint32_t>(Pro7Status::OobSeq); return true; }
        }
        // As the relay does: payload into the GPU-visible slab, then the descriptor.
        cmd = c;
        cmd.payload_offset = 0u;
        const auto* src = base + (append ? L::kAppendSlabOffset : L::kQoSlabOffset) + c.payload_offset;
        if (append) {
            cmd.flags |= kPro7FlagCoherentAppend;
            std::memcpy(app_slab.data(), src, c.payload_bytes);
        } else if (c.payload_bytes) {
            std::memcpy(cmd_slab.data(), src, c.payload_bytes);
        }
        exec(r);
        if (append) {
            if (fault == Fault::Generation && appends.size() == fault_at) ++r.reserved;
            appends.push_back({c.layer, c.past_len, c.n_tokens});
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

bool has(const h5::HttpResponse& r, std::string_view s) { return r.body.find(s) != std::string::npos; }

std::string ingest_body(const std::vector<int32_t>& tokens, const char* id = "\"1\"", const char* fp = "\"77\"") {
    return std::string("{\"repo_id\":") + id + ",\"repo_fingerprint\":" + fp +
           ",\"tokens\":" + nlohmann::json(tokens).dump() + "}";
}

struct Rig {
    Sidecar car;
    ipc::Pro7IpcClient client;
    h5::RepoKvSlab5lHttpBridge bridge{&client};
    const Pool& pool;
    std::vector<uint32_t> passes{kN};    // prefill pass ends
    std::vector<int64_t> encoded;        // what the fake tokenizer returns
    std::function<void()> mid_run = [] {};
    uint32_t runs = 0u;

    Rig(const Pool& p, bool capable = true) : car(capable), pool(p) {
        CHECK(client.connect(car.path, 5000, 30000));
        h5::configure_bridge(bridge, h5::resolve_wiring("1", "9000"));
    }
    ~Rig() { client.disconnect(); }

    h5::HttpResponse route(const char* name, std::string_view body = "{}") {
        h5::HttpResponse r;
        const bool status = std::string_view(name) == "status";
        CHECK(h5::serve(bridge, status ? "GET" : "POST", std::string(h5::kRoutePrefix) + name, body, r));
        return r;
    }
    h5::HttpResponse ingest(std::string_view body, std::string_view method = "POST") {
        return h5::serve_ingest(bridge, method, body, kBos, kVocab,
            [&](std::string_view) { return encoded; },
            [&](const r5::RepoSlab5LMeta& meta, std::span<const int32_t>) {
                ++runs;
                std::exchange(mid_run, [] {})(); // one-shot
                r5::RepoSlabRowStream s(client, meta); // the loop NemoChonkEngine drives after each pass
                for (const uint32_t end : passes)
                    if (!s.advance(end, [&](uint32_t qo, uint32_t at, uint32_t n, uint8_t* k, uint8_t* i) {
                            return pool.read(qo, at, n, k, i); })) break;
                r5::IngestResult r;
                if (s.error() == r5::IngestError::None && !s.complete()) r.error = r5::IngestError::PrefillFailed;
                s.report(r);
                return r;
            });
    }
    void mount() {
        const auto r = route("mount", R"({"fingerprint":77,"warm":true,"bos_stripped":true,"repo_tokens":9000})");
        CHECK(r.status == 200 && has(r, "\"slab_id\":1"));
    }
    void acquire() { CHECK(has(route("acquire", R"({"slab_id":1,"slot":0})"), "\"acquired\":true")); }
};

std::vector<int32_t> repo_tokens(uint32_t n = kN) {
    std::vector<int32_t> t(n);
    for (uint32_t i = 0; i < n; ++i) t[i] = static_cast<int32_t>(1000u + i % 5000u);
    return t;
}

void test_validation() {
    using E = r5::IngestError;
    r5::RepoSlab5LMeta m{};
    m.slab_id = 1u; m.num_tokens = 4u; m.generation = 9u;
    const auto v = [&](std::vector<int32_t> t) { return r5::validate_ingest(m, t, kBos, kVocab); };
    CHECK(v({5, 6, 7, 8}) == E::None);
    CHECK(v({}) == E::EmptyTokens);
    CHECK(v({1, 6, 7, 8}) == E::UnstrippedBos);
    CHECK(v({5, 6, 7, 8, 9}) == E::ExceedsCapacity);
    CHECK(v({5, 6, 7}) == E::TokenCountMismatch);
    CHECK(v({5, -1, 7, 8}) == E::InvalidToken && v({5, 131072, 7, 8}) == E::InvalidToken);
    m.layer_tokens[2] = 1u;
    CHECK(v({5, 6, 7, 8}) == E::NotEmpty);
    m = {};
    CHECK(v({5}) == E::NotMounted);

    std::vector<uint8_t> src(512), dst(480);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 7u);
    CHECK(r5::pack_k4v2_rows(dst.data(), src.data(), 256u, 2u));
    CHECK(!std::memcmp(dst.data(), src.data(), 240u) && !std::memcmp(dst.data() + 240u, src.data() + 256u, 240u));
    CHECK(r5::pack_k4v2_rows(dst.data(), src.data(), 240u, 2u) && !std::memcmp(dst.data(), src.data(), 480u));
    CHECK(!r5::pack_k4v2_rows(dst.data(), src.data(), 288u, 1u));
}

void test_gate(const Pool& pool) {
    const std::string off = "{\"schema\":\"nemochonk.repo-kv-slab-5l-http/v1\",\"enabled\":false}";
    Rig r(pool, false);
    h5::RepoKvSlab5lHttpBridge disabled(&r.client);
    const auto never = [](auto&&...) -> r5::IngestResult { std::abort(); };
    const auto no_encode = [](std::string_view) -> std::vector<int64_t> { std::abort(); };
    for (const char* m : {"GET", "POST", "DELETE"}) {
        const auto d = h5::serve_ingest(disabled, m, "garbage {{{", kBos, kVocab, no_encode, never);
        CHECK(d.status == 200 && d.body == off);
    }
    CHECK(r.ingest("{}", "GET").status == 405);
    const auto u = r.ingest("garbage"); // before the body is parsed
    CHECK(u.status == 503 && has(u, "repo_slab_5l_unavailable") && r.runs == 0u);
}

// The expected attention and LSE, from the rows the engine held, in FP64.
void check_scan(const Pool& pool, uint32_t qo, uint32_t M, uint32_t lo, uint32_t topk,
                const std::vector<float>& q, const std::vector<float>& qi, const std::vector<float>& w,
                const std::vector<float>& out, const std::vector<float>& lse) {
    const uint32_t l = qo - kRepoSlabFirstQo;
    EmuRig ref(kN);
    ref.M = M; ref.past = kN; ref.hot = lo; ref.causal = false;
    ref.idx_i4 = pool.idx[l];
    for (size_t i = 0; i < q.size(); ++i) ref.query[i] = pro7_f32_to_fp16(q[i]);
    for (size_t i = 0; i < qi.size(); ++i) ref.query[q.size() + i] = pro7_f32_to_fp16(qi[i]);
    std::copy(w.begin(), w.end(), ref.wproj.begin());
    std::vector<std::vector<uint32_t>> keys;
    ref_scan_keys(ref, keys);
    const auto rk = ekv::make_rademacher_signs(qo, ekv::kRoleKey);
    const auto rv = ekv::make_rademacher_signs(qo, ekv::kRoleValue);
    double o_err = 0.0, l_err = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (auto& k : keys[m]) k = std::max(k, 1u);
        const auto ids = ref_topk(keys[m], topk, lo);
        std::vector<std::array<float, 256>> kf(topk), vf(topk);
        for (uint32_t i = 0; i < topk; ++i) {
            const uint8_t* row = pool.kv[l].data() + size_t(ids[i]) * kStride;
            uint16_t ks, vs;
            std::memcpy(&ks, row + 192, 2);
            std::memcpy(&vs, row + 208, 2);
            ekv::unpack_k4(row, ks, rk, kf[i].data());
            ekv::unpack_v2(row + 128, vs, rv, vf[i].data());
        }
        for (uint32_t h = 0; h < kQHeads; ++h) {
            const size_t at = size_t{m} * kQHeads + h;
            std::vector<double> a(topk);
            double top = -1e300, sum = 0.0;
            for (uint32_t i = 0; i < topk; ++i) {
                for (uint32_t d = 0; d < kHeadDim; ++d) a[i] += double(q[at * kHeadDim + d]) * double(kf[i][d]) / 16.0;
                top = std::max(top, a[i]);
            }
            std::array<double, 256> o{};
            for (uint32_t i = 0; i < topk; ++i) {
                const double p = std::exp(a[i] - top);
                sum += p;
                for (uint32_t d = 0; d < kHeadDim; ++d) o[d] += p * double(vf[i][d]);
            }
            for (uint32_t d = 0; d < kHeadDim; ++d)
                o_err = std::max(o_err, std::fabs(double(out[at * kHeadDim + d]) - o[d] / sum));
            l_err = std::max(l_err, std::fabs(double(lse[at]) - (top + std::log(sum))));
        }
    }
    std::printf("  w123b scan qo=%u M=%u window=[%u,%u) max_o_err=%.2e max_lse_err=%.2e\n", qo, M, lo, kN, o_err, l_err);
    CHECK(o_err < 1e-5 && l_err < 1e-4);
}

void test_lifecycle(const Pool& pool) {
    Rig r(pool);
    const auto toks = repo_tokens();
    const std::string body = ingest_body(toks);
    CHECK(r.ingest(body).status == 404);
    r.mount();

    // Everything refused here must not reach the engine.
    auto bos = toks;
    bos[0] = kBos;
    auto x = r.ingest(ingest_body(bos));
    CHECK(x.status == 400 && has(x, "\"error\":\"unstripped_bos\"") && has(x, "KILL-1"));
    r.encoded.assign(bos.begin(), bos.end());
    x = r.ingest(R"({"repo_id":"1","repo_fingerprint":"77","text":"<s>x"})");
    CHECK(x.status == 400 && has(x, "KILL-1"));
    r.encoded.clear();
    x = r.ingest(R"({"repo_id":"1","repo_fingerprint":"77","text":""})");
    CHECK(x.status == 400 && has(x, "empty_tokens"));
    CHECK(r.ingest(ingest_body({})).status == 400);
    x = r.ingest(ingest_body(repo_tokens(kN + 1u)));
    CHECK(x.status == 400 && has(x, "exceeds_capacity") && has(x, "\"mounted_tokens\":9000"));
    x = r.ingest(ingest_body(repo_tokens(kN - 1u)));
    CHECK(x.status == 400 && has(x, "token_count_mismatch") && has(x, "\"tokens\":8999"));
    x = r.ingest(ingest_body(toks, "2"));
    CHECK(x.status == 409 && has(x, "repo_mismatch"));
    CHECK(r.ingest(ingest_body(toks, "1", "78")).status == 409);
    for (const char* bad : {"[]", "{", R"({"repo_id":1,"repo_fingerprint":77})", R"({"repo_id":"x","repo_fingerprint":77,"text":"a"})",
                            R"({"repo_id":1,"repo_fingerprint":77,"text":"a","tokens":[5]})",
                            R"({"repo_id":1,"repo_fingerprint":77,"tokens":[5,-3]})",
                            R"({"repo_id":1,"repo_fingerprint":77,"tokens":[5,2.5]})",
                            R"({"repo_id":1,"repo_fingerprint":77,"tokens":[4294967296]})"})
        CHECK(r.ingest(bad).status == 400);
    CHECK(r.runs == 0u && r.car.appends.empty());

    // The text path, with the bridge usable and a second ingest refused while the first one runs.
    r.encoded.assign(toks.begin(), toks.end());
    r.mid_run = [&] {
        CHECK(r.route("status").status == 200);
        const auto second = r.ingest(body);
        CHECK(second.status == 409 && has(second, "ingest_in_progress"));
    };
    x = r.ingest(R"({"repo_id":"1","repo_fingerprint":"77","text":"int main() {}"})");
    CHECK(x.status == 200 && has(x, "\"ok\":true") && has(x, "\"rows_ingested\":9000") && has(x, "\"append_rpcs\":15"));
    CHECK(has(x, "\"valid_layers_mask\":248") && has(x, "\"query_layers_mask\":0") && has(x, "\"ingest_ms\":"));
    CHECK(has(x, "\"generation\":" + std::to_string(r.car.meta.generation)));

    // 4,096 + 4,096 + 808 rows on each layer.
    CHECK(r.car.appends.size() == 15u);
    for (size_t i = 0; i < r.car.appends.size(); ++i) {
        const auto& a = r.car.appends[i];
        CHECK(a.layer == 3u + i % 5u && a.start == (i / 5u) * 4096u && a.rows == (i < 10u ? 4096u : 808u));
    }
    // The real Op 17 unpacker put every byte where the scan reads it, and no padding byte crossed.
    for (uint32_t l = 0; l < kRepoSlabLayers; ++l)
        CHECK(r.car.kv[l] == pool.kv240[l] && r.car.idx[l] == pool.idx[l]);
    CHECK(r.ingest(body).status == 409); // rows are resident

    // Not queryable until slot 0 acquires the complete slab.
    CHECK(has(r.route("status"), "\"valid_layers_mask\":248") && has(r.route("status"), "\"query_layers_mask\":0"));
    r.acquire();
    CHECK(has(r.route("status"), "\"valid_layers_mask\":248") && has(r.route("status"), "\"query_layers_mask\":248"));

    constexpr uint32_t M = 2u, K = 64u;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    const auto half = [&] { return pro7_fp16_to_f32(pro7_f32_to_fp16(d(rng))); };
    std::vector<float> q(M * kQHeads * kHeadDim), qi(M * kIdxHeads * kIdxDim), w(M * kIdxHeads), out(q.size()), lse(M * kQHeads);
    std::generate(q.begin(), q.end(), half);
    std::generate(qi.begin(), qi.end(), half);
    std::generate(w.begin(), w.end(), half);
    const auto scan = [&](uint32_t qo, uint32_t lo, uint32_t len) {
        return r.client.query_repo_slab_5l(qo, M, q.data(), qi.data(), w.data(), K,
            {lo, len, kLiveMemFlagBosStripped, 0.0f}, out.data(), lse.data(), kPro7FlagEden);
    };
    for (uint32_t qo = 3u; qo <= 7u; ++qo) {
        const uint32_t lo = qo == 7u ? 4000u : 0u; // across a chunk boundary
        CHECK(scan(qo, lo, kN - lo));
        check_scan(pool, qo, M, lo, K, q, qi, w, out, lse);
    }
    std::vector<float> o(q.size(), 3.0f), ol = lse; // equal mass: the merge is the mean
    ipc::merge_local_remote_lse_f32(o.data(), ol.data(), out.data(), lse.data(), o.data(), ol.data(), M * kQHeads, kHeadDim);
    for (size_t i = 0; i < o.size(); ++i) if (std::fabs(o[i] - (3.0f + out[i]) / 2.0f) > 1e-5f) { CHECK(false); break; }
    for (size_t i = 0; i < ol.size(); ++i) CHECK(std::fabs(ol[i] - lse[i] - std::log(2.0f)) < 1e-5f);

    CHECK(r.route("tombstone", R"({"slab_id":1,"start_tok":0,"end_tok":100})").status == 200);
    CHECK(scan(5u, 0u, 100u)); // only dead rows: the merge identity
    for (const float v : lse) CHECK(std::isinf(v) && v < 0.0f);
    CHECK(has(r.route("release", R"({"slab_id":1,"slot":0})"), "\"freed\":true"));
    CHECK(r.car.meta.slab_id == 0u && r.car.meta.num_tokens == 0u);
    CHECK(has(r.route("status"), "\"query_layers_mask\":0") && !scan(5u, 0u, 100u));
    CHECK(r.ingest(body).status == 404);
    CHECK(r.car.session_cmds == 0u);
}

void test_faults(const Pool& pool) {
    const std::string body = ingest_body(repo_tokens());
    { // The last of 15 Appends fails: qo 3..6 are complete, yet nothing may be queried, then recover.
        Rig r(pool);
        r.mount();
        r.acquire();
        r.car.fault = Fault::Reject;
        r.car.fault_at = 14u;
        const auto x = r.ingest(body);
        CHECK(x.status == 503 && has(x, "\"ok\":false") && has(x, "\"error\":\"append_rejected\""));
        CHECK(has(x, "\"failed_layer\":7") && has(x, "\"failed_row\":8192") && has(x, "\"rows_ingested\":8192"));
        CHECK(has(x, "\"valid_layers_mask\":120") && has(x, "\"query_layers_mask\":0"));
        CHECK(r.car.appends.size() == 14u);
        CHECK(has(r.route("status"), "\"query_layers_mask\":0") && r.client.repo_slab_5l_query_active() == 0u);
        r.car.fault = Fault::None;
        CHECK(r.ingest(body).status == 409);
        CHECK(r.route("release", R"({"slab_id":1,"all_slots":true})").status == 200);
        r.mount();
        r.acquire();
        r.car.appends.clear();
        r.passes = {5000u, 5000u, kN}; // prefill passes do not align with Append chunks
        const auto y = r.ingest(body);
        CHECK(y.status == 200 && has(y, "\"valid_layers_mask\":248") && has(y, "\"query_layers_mask\":248"));
        CHECK(r.car.appends.size() == 15u && r.car.appends[5].rows == 904u && r.car.appends[10].start == 5000u);
        CHECK(r.car.kv[4] == pool.kv240[4] && r.car.idx[4] == pool.idx[4]);
    }
    { // A response of another generation.
        Rig r(pool);
        r.mount();
        r.acquire();
        r.car.fault = Fault::Generation;
        r.car.fault_at = 6u;
        const auto x = r.ingest(body);
        CHECK(x.status == 503 && has(x, "append_rejected") && has(x, "\"query_layers_mask\":0"));
        CHECK(r.car.appends.size() == 7u);
    }
    { // The slab is released and remounted under the running prefill.
        Rig r(pool);
        r.mount();
        r.mid_run = [&] {
            CHECK(r.route("release", R"({"slab_id":1,"all_slots":true})").status == 200);
            r.mount();
        };
        const auto x = r.ingest(body);
        CHECK(x.status == 409 && has(x, "generation_mismatch") && has(x, "\"rows_ingested\":0"));
        CHECK(r.car.appends.empty());
    }
    { // The sidecar dies: no retry, the slab is gone.
        Rig r(pool);
        r.mount();
        r.acquire();
        r.car.fault = Fault::Dead;
        r.car.fault_at = 3u;
        const auto x = r.ingest(body);
        CHECK(x.status == 503 && has(x, "repo_slab_5l_unavailable") && has(x, "\"query_layers_mask\":0"));
        CHECK(!r.client.connected() && r.car.appends.size() == 3u);
        CHECK(has(r.route("status"), "\"sidecar_capable\":false") && has(r.route("status"), "\"live_slabs\":0"));
    }
    { // The prefill ends early.
        Rig r(pool);
        r.mount();
        r.acquire();
        r.passes = {4096u};
        const auto x = r.ingest(body);
        CHECK(x.status == 500 && has(x, "prefill_failed") && has(x, "\"valid_layers_mask\":0"));
    }
}
} // namespace

int main() {
    const Pool pool(123u);
    test_validation();
    test_gate(pool);
    test_lifecycle(pool);
    test_faults(pool);
    std::printf("test_w123_b_5l_producer_e2e_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}
