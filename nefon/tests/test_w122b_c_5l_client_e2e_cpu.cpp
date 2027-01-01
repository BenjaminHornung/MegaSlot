// Real client, private SHM rings, no server or accelerator.
#include "nemochonk_repo_kv_slab_5l_wiring.hpp"
#include <thread>

using namespace hf::pro7_sidecar;
namespace ipc = hf::nemochonk::pro7_ipc;
namespace http = hf::nemochonk::repo_kv_slab_5l::http;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static void exercise(bool capable) {
    using L = Pro7ShmLayout;
    char path[] = "/dev/shm/w122bc-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0 && ftruncate(fd, L::kTotalBytes) == 0);
    auto* base = static_cast<uint8_t*>(mmap(nullptr, L::kTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    CHECK(base != MAP_FAILED);
    close(fd);
    auto* hdr = new (base + L::kHeaderOffset) Pro7ShmHeader{};
    auto* cmds = new (base + L::kCmdRingOffset) Pro7CmdRing{};
    auto* rsps = new (base + L::kRspRingOffset) Pro7RspRing{};
    hdr->magic0 = kShmMagic0;
    hdr->magic1 = kShmMagic1;
    hdr->abi_ver = kShmAbiVer;
    hdr->arena_bytes = 15ull * kGiB;
    hdr->max_ctx = 6201031;
    hdr->flags = kPro7CapLiveMem | (capable ? kPro7CapRepoSlab5L : 0u);
    hdr->ready_flag.store(1);
    std::atomic<bool> stop{false};
    unsigned mounts = 0, clears = 0, appends = 0, scans = 0;
    std::thread worker([&] {
        while (!stop.load()) {
            Pro7CmdDesc c{};
            if (!cmds->try_pop(c)) { std::this_thread::yield(); continue; }
            const bool valid = validate_cmd(c, L::kQoSlabBytes, L::kAppendSlabBytes, hdr->max_ctx, 1, 0, hdr->flags, 2048);
            Pro7RspDesc r{};
            r.seq = c.seq;
            r.layer = c.layer;
            r.payload_offset = c.payload_offset;
            if (!valid) {
                CHECK(capable && is_repo_slab_ctl(c) && c.n_tokens == 2049);
                r.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            } else if (c.opcode == static_cast<uint16_t>(Pro7Opcode::PingRttBench)) {
                r.aux = c.aux;
                r.payload_bytes = c.payload_bytes;
            } else if (is_repo_slab_ctl(c)) {
                CHECK(capable && c.step == 1);
                r.reserved = 37;
                if (is_repo_slab_append(c)) {
                    const auto* p = base + L::kAppendSlabOffset + c.payload_offset;
                    CHECK(reinterpret_cast<const AppendChunkHdr*>(p)->n_tok == 256);
                    CHECK(p[sizeof(AppendChunkHdr)] == 21 && p[sizeof(AppendChunkHdr) + 256*kK4V2RowBytes] == 42);
                    CHECK(c.layer == 3 + appends && c.past_len == 0);
                    ++appends;
                    r.aux = c.n_tokens;
                } else if (c.aux == static_cast<uint32_t>(Pro7RepoSlabOp::Mount)) {
                    ++mounts;
                    CHECK(c.n_tokens == 256);
                    r.aux = 2048;
                } else {
                    ++clears;
                    r.reserved = 38;
                }
            } else {
                CHECK(capable && is_repo_slab_scan(c) && c.aux == 37 && c.topk == 8);
                auto* slot = base + L::kQoSlabOffset + c.payload_offset;
                const auto h = *reinterpret_cast<const Pro7LiveMemAttnReqHdr*>(slot);
                const auto w = *reinterpret_cast<const Pro7LiveMemCardSpan*>(slot + sizeof(h));
                auto* p = slot + sizeof(h) + 16 * sizeof(w);
                Pro7BcbdTombstoneOverlay t{};
                if (h.n_tombstone_spans) {
                    std::memcpy(&t, p, sizeof(t));
                    p += sizeof(t);
                }
                CHECK(validate_repo_slab_scan_body(c, h, w, t));
                CHECK(c.payload_bytes == repo_slab_scan_req_bytes(c.n_tokens, h.n_tombstone_spans != 0));
                CHECK(h.n_tombstone_spans == (scans == 0 ? 0u : scans == 1 ? 1u : 64u));
                if (h.n_tombstone_spans) CHECK(t.spans[0].start_tok == 0 && t.spans[0].end_tok == 1);
                if (h.n_tombstone_spans == 64) CHECK(t.spans[63].end_tok == 127);
                CHECK(*reinterpret_cast<uint16_t*>(p) == 0x3c00);
                CHECK(*reinterpret_cast<uint16_t*>(p + decode_q_attn_bytes(c.n_tokens)) == 0x4000);
                CHECK(*reinterpret_cast<float*>(p + decode_q_attn_bytes(c.n_tokens) + decode_q_idx_bytes(c.n_tokens)) == 3.f);
                r.payload_bytes = repo_slab_scan_rsp_bytes(c.n_tokens);
                r.aux = scans == 1 ? 0 : 8;
                r.reserved = scans == 3 ? 36 : 37;
                auto* f = reinterpret_cast<float*>(slot);
                const size_t n = size_t(c.n_tokens) * kQHeads * kHeadDim;
                for (size_t j = 0; j < n; ++j) f[j] = 1.00001f + j * 0.00001f;
                for (size_t j = 0; j < c.n_tokens * kQHeads; ++j) f[n+j] = 0.123456f + j;
                ++scans;
            }
            sign_rsp(r);
            CHECK(rsps->try_push(r));
        }
    });
    ipc::Pro7IpcClient client;
    CHECK(client.connect(path, 500, 1000));
    CHECK(unlink(path) == 0);
    CHECK(client.supports_repo_slab_5l() == capable);
    http::RepoKvSlab5lHttpBridge bridge(&client);
    auto call = [&](size_t i, std::string_view body = "{}", int status = 200) {
        http::HttpResponse r;
        CHECK(http::serve(bridge, i ? "POST" : "GET", http::route_path(i), body, r));
        CHECK(r.status == status);
        return r.body;
    };
    http::configure_bridge(bridge, http::resolve_wiring("0", nullptr));
    for (size_t i = 0; i < 6; ++i)
        CHECK(call(i, "bad") == "{\"schema\":\"" + std::string(http::kSchemaTag) + "\",\"enabled\":false}");
    http::configure_bridge(bridge, http::resolve_wiring("1", "256"));
    constexpr auto mount = R"({"fingerprint":9,"warm":true,"bos_stripped":true})";
    constexpr auto ref = R"({"slab_id":1,"slot":0})";
    Pro7RepoSlabMeta meta{};
    if (!capable) {
        CHECK(call(0).find("\"sidecar_capable\":false") != std::string::npos);
        for (size_t i = 1; i < 6; ++i)
            CHECK(call(i, mount, 503).find("repo_slab_5l_unavailable") != std::string::npos);
        CHECK(!client.mount_repo_slab_5l(256, 1, meta));
    } else {
        CHECK(call(0).find("\"sidecar_capable\":true") != std::string::npos);
        call(1, R"({"fingerprint":2,"warm":true,"bos_stripped":true,"repo_tokens":2049})", 503);
        CHECK(call(0).find("\"live_slabs\":0") != std::string::npos);
        auto result = call(1, mount);
        CHECK(result.find("\"slab_id\":1") != std::string::npos && result.find("\"generation\":37") != std::string::npos);
        CHECK(call(1, mount).find("\"reused_shared\":true") != std::string::npos);
        CHECK(call(2, ref).find("\"acquired\":true") != std::string::npos);
        CHECK(!client.repo_slab_5l_query_active());
        meta = client.repo_slab_5l_meta();
        CHECK(meta.generation == 37 && meta.num_tokens == 256 && meta.slab_id == 1);
        std::vector<uint8_t> kv(256*kK4V2RowBytes, 21), idx(256*kIdxI4RowBytes, 42);
        auto stale = meta;
        --stale.generation;
        CHECK(!client.append_repo_slab_5l(stale, 3, 0, kv, idx));
        CHECK(!client.append_repo_slab_5l(meta, 3, 1, kv, idx));
        CHECK(!client.append_repo_slab_5l(meta, 3, 0, kv, std::span(idx).subspan(1)));
        for (uint32_t l = 3; l <= 7; ++l)
            CHECK(client.append_repo_slab_5l(meta, l, 0, kv, idx));
        CHECK(call(0).find("\"capacity_tokens\":2048") != std::string::npos);
        CHECK(meta.valid_layers_mask == 0xf8 && client.repo_slab_5l_query_active());
        CHECK(call(0).find("\"query_layers_mask\":248") != std::string::npos);
        constexpr size_t m = 8, rows = m*kQHeads, n = rows*kHeadDim;
        std::vector<float> q(n, 1), qi(m*kIdxHeads*kIdxDim, 2), weights(m*kIdxHeads, 3), out(n), lse(rows);
        auto scan = [&](uint32_t layer, uint32_t len) {
            return client.query_repo_slab_5l(layer, m, q.data(), qi.data(), weights.data(), 8,
                {0, len, kLiveMemFlagBosStripped, 0}, out.data(), lse.data());
        };
        CHECK(!scan(2, 256) && !scan(8, 256) && !scan(3, 257));
        CHECK(scan(3, 256));
        for (size_t j = 0; j < n; ++j) CHECK(out[j] == 1.00001f + j * 0.00001f);
        for (size_t j = 0; j < rows; ++j) CHECK(lse[j] == 0.123456f + j);
        std::vector<float> local(n, 3), ll = lse;
        ipc::merge_local_remote_lse_f32(local.data(), ll.data(), out.data(), lse.data(), local.data(), ll.data(), rows, kHeadDim);
        CHECK(std::abs(local.back() - (3.f + out.back())/2) < 1e-6f);
        CHECK(std::abs(ll.front() - lse.front() - std::log(2.f)) < 1e-6f);
        CHECK(call(4, R"({"slab_id":1,"start_tok":0,"end_tok":1})").find("\"spans\":1") != std::string::npos);
        CHECK(scan(4, 1));
        for (auto v : out) CHECK(v == 0);
        for (auto v : lse) CHECK(v == -std::numeric_limits<float>::infinity());
        const auto before = local;
        ipc::merge_local_remote_lse_f32(local.data(), ll.data(), out.data(), lse.data(), local.data(), ll.data(), rows, kHeadDim);
        CHECK(before == local);
        Pro7BcbdTombstoneOverlay t{};
        CHECK(!client.set_repo_slab_overlay(1, 37, t, 1, false, true));
        for (uint32_t i = 0; i < 64; ++i) t.spans[i] = {2*i, 2*i+1};
        CHECK(client.set_repo_slab_overlay(1, 37, t, 64, false, true));
        CHECK(scan(7, 256));
        CHECK(!scan(7, 256)); // stale generation
        CHECK(call(5, ref).find("\"triggered\":true") != std::string::npos);
        CHECK(!client.repo_slab_5l_query_active() && !scan(7, 256));
        CHECK(call(0).find("\"query_layers_mask\":0") != std::string::npos);
        CHECK(call(3, ref).find("\"freed\":true") != std::string::npos);
    }
    client.disconnect();
    CHECK(!client.supports_repo_slab_5l());
    stop.store(true);
    worker.join();
    CHECK(mounts == unsigned(capable) && clears == mounts && appends == 5*mounts && scans == 4*mounts);
    munmap(base, L::kTotalBytes);
}

int main() {
    exercise(false);
    exercise(true);
    std::puts("PASS W122b-C SHM, HTTP, FP32 and online LSE");
}
