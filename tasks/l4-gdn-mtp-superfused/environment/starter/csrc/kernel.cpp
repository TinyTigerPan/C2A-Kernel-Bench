#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void gdn_stub_kernel(GM_ADDR out_gm) {
    // TODO: Implement 5-stage GDN MTP decode Ascend C kernel
}

void launch_gdn_mtp(void* stream, void* out_ptr) {
    gdn_stub_kernel<<<1, nullptr, stream>>>(out_ptr);
}
