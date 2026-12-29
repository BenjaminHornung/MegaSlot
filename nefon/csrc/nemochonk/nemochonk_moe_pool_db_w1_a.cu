// Balanced split 1/4: NT=false, BM=0/BF=true, BM=128/BF=true (db+bucket).
#include "nemochonk_moe_pool_db_w1_internal.cuh"

namespace hf::nemochonk {
namespace pool_detail {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template void launch_db_w1<false, true, 128, false>(const DbW1&);
template void launch_db_w1<false, true, 0, false>(const DbW1&);

template void launch_bucket_w1<false, true, 128>(const BucketW1&);
#endif

} // namespace pool_detail
} // namespace hf::nemochonk
