#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void equivariant_cg_tp_kernel(
    GM_ADDR x, GM_ADDR sh, GM_ADDR w, GM_ADDR src_idx, GM_ADDR row_ptr, GM_ADDR out,
    int64_t N_nodes, int64_t E, int64_t C) {
    // Starter stub: implement Ascend C O(3)-Equivariant CG Tensor Product kernel here.
}

void launch_equivariant_cg_tp(
    uint32_t blockDim, void* stream,
    void* x, void* sh, void* w, void* src_idx, void* row_ptr, void* out,
    int64_t N_nodes, int64_t E, int64_t C) {
    equivariant_cg_tp_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(sh),
        reinterpret_cast<uint8_t*>(w), reinterpret_cast<uint8_t*>(src_idx),
        reinterpret_cast<uint8_t*>(row_ptr), reinterpret_cast<uint8_t*>(out),
        N_nodes, E, C);
}
