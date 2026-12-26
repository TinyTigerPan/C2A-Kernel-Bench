#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void jacobi_2d_stub_kernel(GM_ADDR u_gm, GM_ADDR u_new_gm) {
    // TODO: Implement Ascend C kernel for batched_jacobi_9pt_residual
}

void launch_batched_jacobi_9pt(void* stream, void* u, void* u_new) {
    jacobi_2d_stub_kernel<<<1, nullptr, stream>>>(u, u_new);
}
