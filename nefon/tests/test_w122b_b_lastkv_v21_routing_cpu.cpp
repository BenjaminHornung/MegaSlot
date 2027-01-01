// CPU-only. Pass the certified v2.1 directory as argv[1] or LASTKV_V2_DIR.
#include "nemochonk_lastkv_device.hpp"
#include "nemochonk_wsp2_loader.hpp"
#include "settings_registry.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace lk = hf::nemochonk::lastkv;
namespace v2 = lk::v2c;

static lk::Adapter identity() {
    lk::Adapter a{};
    a.mode = lk::Mode::two;
    a.contract_version = 2;
    for (int q = 0; q < 8; ++q) {
        if (lk::donor(a.mode, q) == q) continue;
        auto& l = a.layers[q];
        for (auto* mat : {&l.m_k, &l.m_v, &l.m_idx}) {
            const int d = mat == &l.m_idx ? 128 : 256;
            mat->resize(d*d);
            for (int j = 0; j < d; ++j) (*mat)[j*d+j] = 0x3f80;
        }
    }
    return a;
}

static void certified(const std::string& dir, lk::Adapter& fixture) {
    const auto json = nlohmann::json::parse(std::ifstream(dir + "/lastkv_nope_dsa_v2_contract.json"));
    for (const auto& mode : {"8to1l", "8to2l"}) {
        const auto& spec = json.at("step0_artifacts").at(mode);
        const auto file = dir + "/" + spec.at("filename").get<std::string>();
        auto a = lk::load(file.c_str());
        assert(a && a->step0_identity && a->contract_version == 2);
        assert(a->mode == (std::string(mode) == "8to1l" ? lk::Mode::one : lk::Mode::two));
        std::ifstream in(file, std::ios::binary);
        uint64_t header = 0;
        assert(in.read(reinterpret_cast<char*>(&header), 8));
        in.seekg(header, std::ios::cur);
        std::vector<uint8_t> data(std::istreambuf_iterator<char>{in}, {});
        const auto digest = hf::nemochonk::wsp2::detail::sha256_hex(data.data(), data.size());
        assert(digest == spec.at("payload_sha256").get<std::string>());
        std::printf("%s payload_sha256=%s PASS\n", mode, digest.c_str());
        if (a->mode == lk::Mode::two) fixture = std::move(*a);
    }
}

// Sparse indexer fixture: two nonzero features, four heads. A non-symmetric
// M_idx changes which end of the far bank wins. Compare against analytic ranking.
static double compare(lk::Adapter& a, bool trained, int t) {
    auto& l = a.layers[0];
    const float c = trained ? 0.5f : 0.f;
    if (trained) {
        a.step0_identity = false;
        l.m_idx[1] = l.m_k[1] = l.m_v[1] = lk::f32_to_bf16_rne(c);
        for (int h = 0; h < 16; ++h) l.far_lse_bias[h] = (h-8)/16.f;
    }
    const auto packed = lk::pack_device_matrices_v2(a);
    const auto layout = lk::matrix_buffer_v2(a.mode);
    double worst = 0;
    for (int m = 1; m <= 16; ++m) {
        const int rows = m * 16;
        std::vector<float> idx(m*512), pi(idx.size()), q(rows*256), pq(q.size());
        std::vector<float> local(q.size()), far(q.size()), pv(q.size()), ll(rows), fl(rows), joint(rows);
        std::vector<double> ref(rows*2);
        for (int j = 0; j < m*4; ++j) {
            idx[j*128] = 0.125f;
            idx[j*128+1] = 1.f;
        }
        for (int j = 0; j < rows; ++j) {
            q[j*256] = (j%16+1)/16.f;
            q[j*256+1] = 0.75f;
        }
        lk::cpu_project_idx_rows(idx.data(), m*4, packed.data()+layout.m_idx_t_offset[0]/2, pi.data());
        lk::cpu_project_rows(q.data(), rows, packed.data()+layout.core.m_k_t_offset[0]/2, pq.data());
        for (int r = 0; r < m; ++r) {
            v2::CausalSplit split;
            assert(lk::hot_row_split(t, (r%4)*32768, 32768, 131072, t-r/4, split));
            assert(split.local_count == 5120 && split.far_count == unsigned(t-5119));
            const int n = int(split.far_count);
            std::vector<int> keys(n);
            std::iota(keys.begin(), keys.end(), 0);
            auto score = [&](int p) {
                double sum = 0;
                for (int h = 0; h < 4; ++h) {
                    const auto* x = pi.data() + r*512 + h*128;
                    sum += x[0]*p + x[1]*(n-p)*0.25;
                }
                return sum;
            };
            const int k = std::min(n,2048);
            std::partial_sort(keys.begin(), keys.begin()+k, keys.end(),
                              [&](int x, int y){ return score(x) > score(y); });
            for (int i = 0; i < k; ++i) assert(keys[i] == (trained ? n-1-i : i));
            for (int h = 0; h < 16; ++h) {
                const int j = r*16+h, off = j*256;
                // Two branch softmaxes versus a single FP64 sum with M_v applied per value.
                double zl = 0, zd = 0, vl = 0, vd = 0, z = 0, v0 = 0, v1 = 0;
                for (int p = 0; p <= t; ++p) {
                    const bool donor = p < t-5119;
                    const double key = ((p%31)-15)/16.;
                    const double value = donor && trained ? 0.75 : ((p%29)-14)/16.;
                    if (!donor) {
                        const double w = std::exp(q[off]*key);
                        zl += w;
                        vl += w*value;
                    } else if (trained ? p < n-k : p >= k) continue;
                    const double w = std::exp((q[off]+(donor ? c*q[off+1] : 0))*key +
                                              (donor ? l.far_lse_bias[h] : 0));
                    z += w;
                    v0 += w*value;
                    if (donor) v1 += w*value*c;
                }
                for (int i = 0; i < k; ++i) {
                    const int p = keys[i];
                    const double w = std::exp(pq[off]*((p%31)-15)/16.);
                    zd += w;
                    vd += w*(trained ? 0.75 : ((p%29)-14)/16.);
                }
                local[off] = float(vl/zl);
                far[off] = float(vd/zd);
                ll[j] = float(std::log(zl));
                fl[j] = float(std::log(zd));
                ref[j*2] = v0/z;
                ref[j*2+1] = v1/z;
            }
        }
        lk::cpu_project_rows(far.data(), rows, packed.data()+layout.core.m_v_offset[0]/2, pv.data());
        lk::cpu_merge_rows(local.data(), ll.data(), pv.data(), fl.data(), l.far_lse_bias,
                           rows, local.data(), joint.data());
        for (int j = 0; j < rows; ++j) for (int d = 0; d < 256; ++d) {
            const double error = std::abs(local[j*256+d] - (d < 2 ? ref[j*2+d] : 0.));
            assert(error <= v2::merge_tolerance(8));
            worst = std::max(worst, error);
        }
    }
    return worst;
}

int main(int argc, char** argv) {
    static_assert(lk::kIdxScratchBytes == 32768 && lk::kIdxScratchRows == 64);
    static_assert(lk::matrix_buffer_v2(lk::Mode::two).total_bytes == 2326528);
    static_assert(lk::matrix_buffer_v2(lk::Mode::one).total_bytes == 2621440);
    static_assert(v2::merge_tolerance(60) == 2e-6f);
    bool found = false;
    for (const auto& spec : hf::settings::registry()) {
        if (std::string(spec.name) == "NEFON_LASTKV_ROUTING_ENABLE") {
            assert(std::string(spec.default_value) == "0");
            found = true;
        }
    }
    assert(found);
    lk::DeviceState s;
    assert(!lk::routing_ready(s,true));
    s.device_active = s.self_check_pass = s.has_m_idx = s.merge_self_check_pass = s.causal_split_ready = true;
    assert(!lk::routing_ready(s,true));
    s.lse_export_ready = true;
    assert(!lk::routing_ready(s) && !lk::route_for_layer(s, lk::Mode::two, 0).active);
    s.routing_active = lk::routing_ready(s,true);
    assert(lk::route_for_layer(s, lk::Mode::two, 0).donor_qo == 3);
    assert(!lk::route_for_layer(s, lk::Mode::two, 7).active);
    v2::CausalSplit split;
    for (int t : {0, 2048, 5119}) {
        assert(lk::hot_row_split(t,0,32768,32768,t,split) && !split.far_count);
        assert(split.local_start == 0 && split.local_count == unsigned(t+1));
    }
    assert(!lk::hot_row_split(32768,0,32768,32768,32768,split));
    assert(!lk::hot_row_split(5120,98305,32768,131072,5120,split));
    assert(!lk::hot_row_split(5120,0,32768,32768,0,split));
    auto a = identity();
    const char* dir = argc > 1 ? argv[1] : std::getenv("LASTKV_V2_DIR");
    if (dir && *dir) certified(dir, a);
    else std::puts("Certified files NOT RUN (set LASTKV_V2_DIR)");
    s.counts.cold = 3;
    s.counts.warm = 4;
    const auto h = lk::health(&a, lk::DeviceState(s));
    assert(h.at("routing_steps") == 7 && h.at("supported_paths").size() == 2 &&
           h.at("gated_paths").size() == 6 && !h.at("reclaim_enabled").get<bool>());
    for (bool trained : {false,true}) for (int t : {5120,8192,32767})
        std::printf("M=1..16 t=%d %s max|dO|=%.9g PASS\n", t, trained ? "nonidentity" : "identity",
                    compare(a,trained,t));
}
