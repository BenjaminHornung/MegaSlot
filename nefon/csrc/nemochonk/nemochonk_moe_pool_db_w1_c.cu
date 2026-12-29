// Balanced split 3/4: NT=false, BM=256 (I8=0/1), BM=0/BF=false, BM=128/BF=false & BM=64 (db+bucket).
#include "nemochonk_moe_pool_db_w1_internal.cuh"

namespace hf::nemochonk {
namespace pool_detail {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template void launch_db_w1<false, false, 64, false>(const DbW1&);
template void launch_db_w1<false, true, 64, false>(const DbW1&);
template void launch_db_w1<false, false, 128, false>(const DbW1&);
template void launch_db_w1<false, false, 0, false>(const DbW1&);
template void launch_db_w1<false, true, 256, false>(const DbW1&);
template void launch_db_w1<false, true, 256, true>(const DbW1&);

template void launch_bucket_w1<false, false, 64>(const BucketW1&);
template void launch_bucket_w1<false, true, 64>(const BucketW1&);
template void launch_bucket_w1<false, false, 128>(const BucketW1&);
#endif

} // namespace pool_detail
} // namespace hf::nemochonk
