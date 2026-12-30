#define HF_EXL3_VERIFY_SPLITK_OWNER
#include "moe_trellis_verify_internal.cuh"

namespace hf {

template<> void submit_exl3_linear<6>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<6>(args);
}
template<> void submit_exl3_linear<8>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<8>(args);
}
template<> void submit_exl3_linear<35>(const Exl3VerifyLinearArgs& args) {
    submit_exl3_linear_impl<35>(args);
}
template<> void submit_exl3_ffn_w1<6>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<6>(args);
}
template<> void submit_exl3_ffn_w1<8>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<8>(args);
}
template<> void submit_exl3_ffn_w1<35>(const Exl3VerifyFfnW1Args& args) {
    submit_exl3_ffn_w1_impl<35>(args);
}
template<> void submit_exl3_ffn_w2<6>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<6>(args);
}
template<> void submit_exl3_ffn_w2<8>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<8>(args);
}
template<> void submit_exl3_rmsnorm_w85<8>(const Exl3VerifyRmsnormW85Args& args) {
    submit_exl3_rmsnorm_w85_impl<8>(args);
}
template<> void submit_exl3_ffn_w2<35>(const Exl3VerifyFfnW2Args& args) {
    submit_exl3_ffn_w2_impl<35>(args);
}

} // namespace hf
