// Balanced split 1/4: w2_db NT=false, BM=0/BF=true, BM=256/BF=true.
#include "nemochonk_moe_pool_pf_w2_internal.cuh"

namespace hf::nemochonk {
namespace pool_detail {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template void launch_db_w2<false, true, 0>(const DbW2&);
template void launch_db_w2<false, true, 256>(const DbW2&);
#endif

} // namespace pool_detail
} // namespace hf::nemochonk
