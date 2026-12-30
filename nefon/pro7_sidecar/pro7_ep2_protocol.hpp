#pragma once
#include "pro7_ipc_protocol.hpp"
#include <cmath>

namespace hf::pro7_sidecar {
constexpr int Ep2L = 768, Ep2FF = 4096, Ep2Routes = 40;

struct Ep2LoadExpert {
    Pro7Opcode opcode;
    uint16_t layer, id, bits1, bits2, ff;
    uint32_t bytes;
};

// One slot in flight. Buffers live in separate mappings from the DSA ring.
// The producer never publishes a new ticket before consuming its predecessor.
struct alignas(64) Ep2LayerReq {
    uint64_t ticket;
    Pro7Opcode opcode;
    uint16_t layer, m, k;
    float clamp;
    int16_t slot[Ep2Routes]; // absolute slot in ordered manifest, -1 local
    float weight[Ep2Routes];
    float x[4][Ep2L];
};
struct alignas(64) Ep2LayerRsp {
    uint64_t ticket;
    Pro7Status status;
    float y[4][Ep2L];
};
struct Ep2Mailbox {
    alignas(64) uint64_t cmd;
    alignas(64) uint64_t rsp;
    Ep2LayerReq request;
    Ep2LayerRsp response;
};

constexpr int ep2_rate2(int bits) {
    return bits == 15 ? 3 : bits == 2 ? 4 : bits == 3 ? 6 : 0;
}
constexpr uint32_t ep2_matrix_bytes(int ff, int bits) {
    return Ep2L * ff / 16 * ep2_rate2(bits);
}
constexpr uint32_t ep2_bytes(const Ep2LoadExpert& e) {
    return ep2_matrix_bytes(e.ff,e.bits1) + ep2_matrix_bytes(e.ff,e.bits2)
         + 4u * (Ep2L + e.ff);
}

// Match compute_exl3_expert_offsets: K-major W1, FP16 U1,V1, W2, FP16 U2,V2.
// Copy accepted payloads at off_hot_experts + relative[slot] before capture.
// Keep the manifest in host RAM, upload descriptors from reserved workspace.
struct Ep2Manifest {
    int16_t expert_slot_map[28][512];
    uint32_t relative[28*128]{};
    uint64_t used = 0;
    int count = 0;
    const int k;
    explicit Ep2Manifest(int hot = 96) : k(hot) {
        for (auto& row : expert_slot_map) for (auto& s : row) s = -1;
    }
    bool append(const Ep2LoadExpert& e, const Pro7Hbm2ArenaLayout& a) {
        if (!a.ok || k < 64 || k > 128 || e.opcode != Pro7Opcode::Ep2LoadExpert ||
            e.layer >= 28 || e.layer != count/k || e.id >= 512 ||
            expert_slot_map[e.layer][e.id] >= 0 || !e.ff || e.ff > Ep2FF || e.ff%128 ||
            !ep2_rate2(e.bits1) || !ep2_rate2(e.bits2) || e.bytes != ep2_bytes(e) ||
            used + e.bytes > a.bytes_hot_experts || used > UINT32_MAX) return false;
        relative[count] = static_cast<uint32_t>(used);
        expert_slot_map[e.layer][e.id] = static_cast<int16_t>(count++);
        used += e.bytes;
        return true;
    }
    bool valid(const Ep2LayerReq& r) const {
        return k >= 64 && k <= 128 && count == 28*k && valid_request(r,k);
    }
#ifdef __HIPCC__
    __host__ __device__
#endif
    static bool valid_request(const Ep2LayerReq& r, int k) {
        if (k < 64 || k > 128 || !r.ticket ||
            r.opcode != Pro7Opcode::Ep2RunLayer || r.layer >= 28 ||
            !r.m || r.m > 4 || !r.k || r.k > 10 || !__builtin_isfinite(r.clamp)) return false;
        for (int i=0; i<r.m*r.k; ++i)
            if (!__builtin_isfinite(r.weight[i]) || (r.slot[i] != -1 &&
                (r.slot[i] < r.layer*k || r.slot[i] >= (r.layer+1)*k))) return false;
        return true;
    }
};
} // namespace hf::pro7_sidecar
