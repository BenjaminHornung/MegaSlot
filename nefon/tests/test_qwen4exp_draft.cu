#include "qwen4exp_draft.hpp"
#include "gguf_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace hf;
using namespace hf::qwen4exp;

namespace {

static void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
}
static void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
}
static void write_f32(std::vector<uint8_t>& buf, float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    write_u32(buf, u);
}
static void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u64(buf, uint64_t(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}
static void kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
    write_str(buf, k);
    write_u32(buf, 8); // GGUF_TYPE_STRING
    write_str(buf, v);
}
static void kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    write_str(buf, k);
    write_u32(buf, 4); // GGUF_TYPE_UINT32
    write_u32(buf, v);
}
static void kv_f32(std::vector<uint8_t>& buf, const std::string& k, float v) {
    write_str(buf, k);
    write_u32(buf, 6); // GGUF_TYPE_FLOAT32
    write_f32(buf, v);
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims; // GGUF order: [cols, rows] for 2D, [n] for 1D
    std::vector<float> data;
};

static std::vector<float> make_weights(size_t n, uint32_t seed, float scale = 0.08f, float bias = 0.0f) {
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        float u = (float(x & 0xFFFFu) / 32768.0f) - 1.0f;
        out[i] = u * scale + bias;
    }
    return out;
}

static void write_synthetic_draft_gguf(const std::string& path) {
    constexpr int L = 2, H = 128, FF = 256, HQ = 4, HKV = 2, D = 32, V = 64;
    std::vector<SynthTensor> tensors;
    uint32_t seed = 1;
    auto add1 = [&](const std::string& name, int n, float bias) {
        tensors.push_back({name, {uint64_t(n)}, make_weights(size_t(n), seed++, 0.05f, bias)});
    };
    auto add2 = [&](const std::string& name, int rows, int cols) {
        tensors.push_back({name, {uint64_t(cols), uint64_t(rows)}, make_weights(size_t(rows) * size_t(cols), seed++, 0.08f, 0.0f)});
    };

    add2("token_embd.weight", V, H);
    add2("output.weight", V, H);
    add1("output_norm.weight", H, 1.0f);
    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add1(p + "attn_norm.weight", H, 1.0f);
        add1(p + "ffn_norm.weight", H, 1.0f);
        add2(p + "attn_q.weight", HQ * D, H);
        add2(p + "attn_k.weight", HKV * D, H);
        add2(p + "attn_v.weight", HKV * D, H);
        add2(p + "attn_output.weight", H, HQ * D);
        add1(p + "attn_q.bias", HQ * D, 0.0f);
        add1(p + "attn_k.bias", HKV * D, 0.0f);
        add1(p + "attn_v.bias", HKV * D, 0.0f);
        add1(p + "attn_q_norm.weight", D, 1.0f);
        add1(p + "attn_k_norm.weight", D, 1.0f);
        add2(p + "ffn_gate.weight", FF, H);
        add2(p + "ffn_up.weight", FF, H);
        add2(p + "ffn_down.weight", H, FF);
    }

    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    write_u32(buf, 3); // GGUF v3
    write_u64(buf, uint64_t(tensors.size()));
    write_u64(buf, 11); // metadata KV count

    kv_str(buf, "general.architecture", "qwen3");
    kv_str(buf, "general.name", "synthetic-qwen3-draft");
    kv_u32(buf, "qwen3.block_count", L);
    kv_u32(buf, "qwen3.embedding_length", H);
    kv_u32(buf, "qwen3.feed_forward_length", FF);
    kv_u32(buf, "qwen3.attention.head_count", HQ);
    kv_u32(buf, "qwen3.attention.head_count_kv", HKV);
    kv_u32(buf, "qwen3.attention.key_length", D);
    kv_u32(buf, "qwen3.context_length", 1024);
    kv_f32(buf, "qwen3.rope.freq_base", 1000000.0f);
    kv_f32(buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);

    uint64_t offset = 0;
    for (const auto& t : tensors) {
        write_str(buf, t.name);
        write_u32(buf, uint32_t(t.dims.size()));
        for (auto d : t.dims) write_u64(buf, d);
        write_u32(buf, uint32_t(GgmlType::F32));
        write_u64(buf, offset);
        const uint64_t nb = uint64_t(t.data.size()) * sizeof(float);
        offset += (nb + 31ULL) & ~31ULL;
    }

    // Align tensor data start to 32 bytes
    while ((buf.size() & 31ULL) != 0) buf.push_back(0);

    for (const auto& t : tensors) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(t.data.data());
        const size_t nb = t.data.size() * sizeof(float);
        buf.insert(buf.end(), p, p + nb);
        while ((buf.size() & 31ULL) != 0) buf.push_back(0);
    }

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    ofs.close();
}

} // namespace

int main() {
    const std::string tmp_path = "/tmp/nefon_test_draft_" + std::to_string(getpid()) + ".gguf";
    write_synthetic_draft_gguf(tmp_path);

    int rc = 0;
    try {
        Qwen4ExpDraftModel draft;
        draft.init(tmp_path, /*max_seq_len=*/256, /*device_id=*/0);

        const std::vector<int64_t> prompt = {1, 5, 9, 13, 17, 21, 25};

        // 1. Batched prefill vs token-by-token decode parity
        const int32_t t_batch = draft.prefill(prompt.data(), int(prompt.size()));
        std::vector<int64_t> seq_batch = {t_batch};
        int64_t cur = t_batch;
        for (int i = 0; i < 6; ++i) {
            cur = draft.decode_step(cur);
            seq_batch.push_back(cur);
        }

        draft.reset();
        int32_t t_step = 0;
        for (int64_t tok : prompt) t_step = draft.decode_step(tok);
        if (t_step != t_batch) {
            std::fprintf(stderr, "FAIL: batched prefill (%d) != step-by-step (%d)\n", t_batch, t_step);
            rc = 1;
        }

        // 2. draft_k_tokens + O(1) rewind_to + sync_history exact parity
        int64_t drafted[6] = {};
        const int dk = draft.draft_k_tokens(t_step, 6, drafted);
        if (dk != 6) {
            std::fprintf(stderr, "FAIL: draft_k_tokens returned %d != 6\n", dk);
            rc = 1;
        }
        for (int i = 0; i < 6; ++i) {
            if (drafted[i] != seq_batch[size_t(i + 1)]) {
                std::fprintf(stderr, "FAIL: draft[%d]=%lld != expected=%lld\n",
                             i, (long long)drafted[i], (long long)seq_batch[size_t(i + 1)]);
                rc = 1;
            }
        }

        // Rewind to mid-draft, sync to modified history, verify deterministic consistency
        std::vector<int64_t> accepted_hist = prompt;
        accepted_hist.push_back(t_step);
        accepted_hist.push_back(drafted[0]);
        accepted_hist.push_back(drafted[1]);
        draft.rewind_to(int(prompt.size()) + 1);
        draft.sync_history(accepted_hist);
        if (draft.cur_pos() != int(accepted_hist.size())) {
            std::fprintf(stderr, "FAIL: sync_history cur_pos=%d != %zu\n",
                         draft.cur_pos(), accepted_hist.size());
            rc = 1;
        }
        const int32_t next_after_sync = draft.decode_step(drafted[2]);
        if (next_after_sync != drafted[3]) {
            std::fprintf(stderr, "FAIL: post-rewind decode (%d) != drafted[3] (%lld)\n",
                         next_after_sync, (long long)drafted[3]);
            rc = 1;
        }

        if (rc == 0) {
            std::printf("[test_qwen4exp_draft] PASSED (prefill/decode parity, K=6 drafting, O(1) KV rewind & sync)!\n");
        }
        draft.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        rc = 1;
    }

    (void)std::remove(tmp_path.c_str());
    return rc;
}
