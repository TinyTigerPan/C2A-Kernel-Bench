#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void quantum_statevector_2q_gate_kernel(
    GM_ADDR sv_re, GM_ADDR sv_im, GM_ADDR gate_re, GM_ADDR gate_im,
    GM_ADDR out_re, GM_ADDR out_im,
    int64_t N, int32_t target0, int32_t target1, int64_t ctrl_mask) {
    // Starter stub: implement Ascend C 2-qubit controlled gate kernel here.
}

void launch_quantum_statevector_2q_gate(
    uint32_t blockDim, void* stream,
    void* sv_re, void* sv_im, void* gate_re, void* gate_im,
    void* out_re, void* out_im,
    int64_t N, int32_t target0, int32_t target1, int64_t ctrl_mask) {
    quantum_statevector_2q_gate_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(sv_re), reinterpret_cast<uint8_t*>(sv_im),
        reinterpret_cast<uint8_t*>(gate_re), reinterpret_cast<uint8_t*>(gate_im),
        reinterpret_cast<uint8_t*>(out_re), reinterpret_cast<uint8_t*>(out_im),
        N, target0, target1, ctrl_mask);
}
