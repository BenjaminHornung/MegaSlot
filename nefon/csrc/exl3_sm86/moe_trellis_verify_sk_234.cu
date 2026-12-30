#define HF_EXL3_VERIFY_SPLITK_OWNER
#include "moe_trellis_verify_internal.cuh"

namespace hf {

template<> void submit_exl3_linear<2>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<2>(args);
}
template<> void submit_exl3_linear<3>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<3>(args);
}
template<> void submit_exl3_linear<4>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<4>(args);
}
template<> void submit_exl3_ffn_w1<2>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<2>(args);
}
template<> void submit_exl3_ffn_w1<3>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<3>(args);
}
template<> void submit_exl3_ffn_w1<4>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<4>(args);
}
template<> void submit_exl3_ffn_w2<2>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<2>(args);
}
template<> void submit_exl3_ffn_w2<3>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<3>(args);
}
template<> void submit_exl3_ffn_w2<4>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<4>(args);
}
template<> void submit_exl3_rmsnorm_w85<4>(const Exl3VerifyRmsnormW85Args& args) {
    submit_exl3_rmsnorm_w85_impl<4>(args);
}

} // namespace hf
