// Balanced split 3/4: w2_db NT=false BM=0/BF=false, BM=64 & BM=128 (db+bucket) + w2_pf NT=false.
#include "nemochonk_moe_pool_pf_w2_internal.cuh"

namespace hf::nemochonk {
namespace pool_detail {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template void launch_db_w2<false, false, 64>(const DbW2&);
template void launch_db_w2<false, true, 64>(const DbW2&);
template void launch_db_w2<false, false, 128>(const DbW2&);
template void launch_db_w2<false, true, 128>(const DbW2&);
template void launch_db_w2<false, false, 0>(const DbW2&);

template void launch_bucket_w2<false, false, 64>(const BucketW2&);
template void launch_bucket_w2<false, true, 64>(const BucketW2&);
template void launch_bucket_w2<false, false, 128>(const BucketW2&);
template void launch_bucket_w2<false, true, 128>(const BucketW2&);
#endif

template void launch_prefill_w2<false, false, false, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 2, 128>(const PrefillW2&);

} // namespace pool_detail
} // namespace hf::nemochonk
