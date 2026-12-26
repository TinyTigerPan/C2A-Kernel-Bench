#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void deform_grid_stub_kernel(GM_ADDR feat_gm, GM_ADDR out_gm) {
    // TODO: Implement Ascend C kernel for deform_bilinear_grid_sample
}

void launch_deform_bilinear_grid_sample(void* stream, void* feat, void* out) {
    deform_grid_stub_kernel<<<1, nullptr, stream>>>(feat, out);
}
