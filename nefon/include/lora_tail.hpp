#pragma once
// ============================================================================
// Native-Linux pack / L: the runtime LoRA of a projection as its tail (NEFON_GRAPH_LORA_TAIL=1)
//
// A LoRA target costs two kernels behind its projection: stage 1 (h = A x) and stage 2 (y += B h). With one active slot that is
// 304 kernels and 304 barriers more per decode step. Stage 1 needs nothing from the projection, both read the same x. So it runs
// next to the projection. Stage 2 needs both results, and it splits into the same 128-column blocks as the epilogue of the
// projection. exl3_splitk_f32_lds_kernel already knows which workgroup finishes a block last. A second counter per block counts
// two arrivals: "this block of y is complete" and "stage 1 is complete". Whoever comes second runs stage 2 for that block.
// Nobody waits in a loop. The residual update of pack / J follows in the same way.
//
// The engine does not know about this. The graph pass in csrc/runtime/graph_any_order.cu finds projection, stage 1 and stage 2 in
// the captured graph and replaces them. Plain C++, no device code in this file.
// ============================================================================
#include <cstddef>
#include <cstdint>

namespace hf {

struct LoraTail {
    enum Kind : int {
        Int8 = 1,       // table[0] is a RuntimeLoRAInt8SlotDesc table, else up to three RuntimeLoRASlotDesc tables (BF16)
        Relu2Wht = 2,   // y = clamped_relu2(y + LoRA), rotated = FP16(WHT128(y * w2_suh)), else y += LoRA
        KeepAct = 4,    // Relu2Wht: y is needed later, store it
        Wide = 8,       // BF16 stage 1 sums over 256 lanes (one row, 2,048 inputs or more), else over 128
        InOrder = 16,   // not a LoRA flag: the epilogue adds the partial sums one after the other, like wht128_reduce_out_svh_kernel
    };
    uint32_t* arrivals = nullptr;      // [column blocks], zero between uses. nullptr = no LoRA here. First member on purpose
    uint32_t* groups_done = nullptr;   // counts finished stage-1 workgroups, zero between uses
    const void* table[3] = {};         // slot 0, slot 1, pointer to the table of slot 2
    const float* x = nullptr;          // [M, in_dim] input of the projection
    float* h = nullptr;                // [slots, M, stride] result of stage 1
    float* y = nullptr;                // [M, out_dim] result of the projection
    const void* w2_suh = nullptr;      // Relu2Wht: input signs of the next projection, FP16
    void* rotated = nullptr;           // Relu2Wht: input of the next projection, FP16
    const uint8_t* phase = nullptr;    // [M] 0 prompt, 1 think, 2 answer. May be nullptr
    float clamp = 0.0f;
    int slot = 0;                      // row of the slot tables
    int M = 0, in_dim = 0, out_dim = 0, stride = 0;
    int groups = 0;                    // stage-1 workgroups
    int kind = 0;
};
static_assert(offsetof(LoraTail, arrivals) == 0 && offsetof(LoraTail, clamp) == 88 && sizeof(LoraTail) == 120);

inline constexpr int kLoraTailMaxRows = 8;       // one wave of the epilogue per row (legacy M<=8 default)
inline constexpr int kLoraTailB4MaxRows = 16;    // Wave-112 Track A: B=4 M=9..16 Patch-L LoRA tail fusion
inline constexpr int kLoraTailMaxStride = 64;    // ranks per slot
inline constexpr int kLoraTailMaxBlocks = 96;    // 12,288 columns, dense FFN
inline constexpr int kLoraTailRanksI8 = 4;       // ranks per stage-1 workgroup, INT8

// Same layout as RuntimeLoRASlotDesc and RuntimeLoRAInt8SlotDesc (nemochonk_runtime_lora.cuh). The projection sources do not
// include that header, nemochonk_runtime_lora.cu checks that both agree.
struct LoraSlotBf16 {
    const uint16_t* a;      // [rank, in_dim]
    const uint16_t* b;      // [rank, out_dim]
    float scale;
    int rank, in_dim, out_dim;
    uint32_t phase_gate;    // 0 always, 1 think rows, 2 answer rows
    float user_scale;       // Wave-87 T2: occupies existing 4B trailing padding (sizeof stays 40B)
};
struct LoraSlotInt8 {
    const int8_t* a;        // [rank, in_dim]
    const int8_t* b;        // [rank, out_dim]
    const float* a_scale;   // [rank]
    const float* b_scale;   // [rank]
    int rank, in_dim, out_dim;
    uint32_t phase_gate;
    const float* a_groups;  // [rank, in_dim / a_group] or nullptr
    const float* b_groups;  // [rank, out_dim / b_group] or nullptr
    int a_group, b_group;
};

inline constexpr int lora_stage1_groups(int kind, int stride) noexcept {
    return (kind & LoraTail::Int8) ? (stride + kLoraTailRanksI8 - 1) / kLoraTailRanksI8
         : (kind & LoraTail::Wide) ? stride : (stride + 1) / 2;
}

} // namespace hf
