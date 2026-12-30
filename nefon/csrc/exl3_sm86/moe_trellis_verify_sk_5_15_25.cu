#define HF_EXL3_VERIFY_SPLITK_OWNER
#include "moe_trellis_verify_internal.cuh"

namespace hf {

template<> void submit_exl3_linear<5>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<5>(args);
}
template<> void submit_exl3_linear<15>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<15>(args);
}
template<> void submit_exl3_linear<25>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<25>(args);
}
template<> void submit_exl3_ffn_w1<5>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<5>(args);
}
template<> void submit_exl3_ffn_w1<15>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<15>(args);
}
template<> void submit_exl3_ffn_w1<25>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<25>(args);
}
template<> void submit_exl3_ffn_w2<5>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<5>(args);
}
template<> void submit_exl3_rmsnorm_w85<5>(const Exl3VerifyRmsnormW85Args& args) {
    submit_exl3_rmsnorm_w85_impl<5>(args);
}
template<> void submit_exl3_ffn_w2<15>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<15>(args);
}
template<> void submit_exl3_ffn_w2<25>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<25>(args);
}

} // namespace hf
