#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void deformable_attn_msda_kernel(
    GM_ADDR value, GM_ADDR spatial_shapes, GM_ADDR level_start_index,
    GM_ADDR sampling_locations, GM_ADDR attention_weights, GM_ADDR output,
    int64_t B, int64_t S, int64_t Q, int32_t M, int32_t L, int32_t P, int32_t C) {
    // Starter stub: implement Ascend C Multi-Scale Deformable Attention kernel here.
}

void launch_deformable_attn_msda(
    uint32_t blockDim, void* stream,
    void* value, void* spatial_shapes, void* level_start_index,
    void* sampling_locations, void* attention_weights, void* output,
    int64_t B, int64_t S, int64_t Q, int32_t M, int32_t L, int32_t P, int32_t C) {
    deformable_attn_msda_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(value), reinterpret_cast<uint8_t*>(spatial_shapes),
        reinterpret_cast<uint8_t*>(level_start_index), reinterpret_cast<uint8_t*>(sampling_locations),
        reinterpret_cast<uint8_t*>(attention_weights), reinterpret_cast<uint8_t*>(output),
        B, S, Q, M, L, P, C);
}
