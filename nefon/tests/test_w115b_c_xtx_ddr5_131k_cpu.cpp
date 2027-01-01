#include "nemochonk_linear_idx_stage.hpp"
#include "nemochonk_longctx_zero_collapse.hpp"
#include "nemochonk_stream_index.hpp"
#include <cstdio>
#include <cstdlib>

using namespace hf::nemochonk;
using namespace hf::nemochonk::longctx_w108h;

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) check((x), __LINE__)

int main() {
    static_assert(!local_spill_step(131072, 4, 131072, true, false, false));
    static_assert(local_spill_step(131073, 4, 131072, true, false, false));
    static_assert(!local_spill_step(135000, 4, 131072, true, true, false));
    static_assert(!local_spill_step(135000, 4, 131072, true, false, true));
    static_assert(!local_spill_step(135000, 4, 131072, false, false, false));
    static_assert(local_spill_step(393211, 4, 131072, true, false, false));
    static_assert(!local_spill_step(393212, 4, 131072, true, false, false));
    static_assert(snapshot_m1_allowed(true, true, true, true, true));
    static_assert(!snapshot_m1_allowed(true, true, false, true, true));
    static_assert(!snapshot_m1_allowed(true, true, true, false, true));
    static_assert(!snapshot_m1_allowed(true, true, true, true, false));
    static_assert(!snapshot_m1_allowed(false, true, true, true, true));
    static_assert(local_idx_bucket(false, 135000) == 0);
    static_assert(local_idx_bucket(true, 196608) == 3);
    static_assert(local_idx_bucket(true, 196609) == 4);
    static_assert(local_idx_bucket(true, 327681) == 0);

    using namespace linear_idx_stage;
    for (int end : {135000, 233016, 233017, 243000, 327680, 335000, 393215}) {
        LinearIdxStageInput in{};
        in.enabled = in.idx_pageable = in.has_scratch_bf16 = in.has_bounce_host = true;
        in.has_host_idx_layer = in.use_sparse = true;
        in.M = 4;
        in.total_pos = end;
        in.dsa_topk = 2048;
        in.row_bytes = 72;
        in.bounce_bytes = 16u << 20;
        in.scratch_bytes = 32u << 20;
        CHECK(!plan_linear_idx_stage(in).eligible);
        in.local_verify = true;
        const auto plan = plan_linear_idx_stage(in);
        CHECK(plan.eligible);
        size_t copied = 0;
        for (size_t i = 0; i < plan.num_chunks; ++i) {
            const auto part = chunk_at(plan, i);
            CHECK(part.byte_off == copied && part.half_idx == int(i % 2));
            CHECK(part.byte_count <= plan.half_bytes && part.byte_count % 72 == 0);
            copied += part.byte_count;
        }
        CHECK(copied == size_t(end) * 72);
        in.is_batch_packet = true;
        CHECK(!plan_linear_idx_stage(in).eligible);
        in.is_batch_packet = false;
        in.stream_capturing = true;
        CHECK(!plan_linear_idx_stage(in).eligible);
        in.stream_capturing = false;
        in.scratch_bytes = copied - 1;
        CHECK(!plan_linear_idx_stage(in).eligible);

        const int bucket = local_idx_bucket(true, end);
        const int cap = bucket ? bucket * 65536 : 8388608;
        CHECK(cap >= end);
        const int p = compute_stream_decode_partitions(16u << 20, 4, 2048, 192, cap);
        CHECK(p == (end <= 196608 ? 96 : end <= 262144 ? 128 : end <= 327680 ? 160 : 192));
        std::vector<ScorePair> scores(end);
        for (int i = 0; i < end; ++i) scores[i] = {unsigned(i % 53), i};
        const auto ref = exact_global_topk_pairs_cpu(scores.data(), end, 2048);
        const auto got = partition_merge_topk_pairs_cpu(scores.data(), end, 2048, (end+p-1)/p);
        CHECK(got.size() == ref.size());
        for (size_t i = 0; i < ref.size(); ++i) CHECK(got[i].idx == ref[i].idx);
        std::printf("end=%d partitions=%d chunks=%zu\n", end, p, plan.num_chunks);
    }
    std::puts("W115b-C PASS");
}
