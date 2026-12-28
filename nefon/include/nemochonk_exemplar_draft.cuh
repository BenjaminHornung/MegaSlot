#pragma once
// GPU side of the Exemplar Draft Memory, see nemochonk_exemplar_draft.hpp.
#include "nemochonk_exemplar_draft.hpp"
#include <cuda_runtime.h>

namespace hf::nemochonk::edm {

// Runs directly behind the DH16 launch of one draft step (graph-capturable, one CTA of 256 threads, 786 KiB of keys).
//   d_kv_pos != nullptr: ring row = *d_kv_pos & 15 (captured graphs), otherwise kv_pos & 15
//   apply: replace *d_tok_io / *d_prob_io on a hit with an active entry; false = observe only
void launch_edm_match(const int32_t* d_keys, const Meta* d_meta, const float* d_x, int32_t* d_ring, Hit* d_hits,
                      const int32_t* d_kv_pos, int kv_pos, float tau, bool apply,
                      int32_t* d_tok_io, float* d_prob_io, const int32_t* d_early_stop, cudaStream_t stream);

// Copies ring row -> key column (transposed layout [kWords][kEntries]).
void launch_edm_insert(int32_t* d_keys, const int32_t* d_ring, int row, int entry, cudaStream_t stream);

}  // namespace hf::nemochonk::edm
