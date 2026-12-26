#include <cuda_runtime.h>
#include <stdint.h>

// Native CUDA sm_90 Multi-Control 2-Qubit Unitary Gate Statevector Contraction
// Inspired by NVIDIA/cuQuantum custatevec gate_application.cu

__global__ void quantum_statevector_2q_gate_kernel(
    const float* __restrict__ sv_re,
    const float* __restrict__ sv_im,
    const float* __restrict__ gate_re,
    const float* __restrict__ gate_im,
    float* __restrict__ out_re,
    float* __restrict__ out_im,
    int64_t num_quads,
    int target0,
    int target1,
    int64_t ctrl_mask)
{
    __shared__ float sGr[16];
    __shared__ float sGi[16];
    if (threadIdx.x < 16) {
        sGr[threadIdx.x] = gate_re[threadIdx.x];
        sGi[threadIdx.x] = gate_im[threadIdx.x];
    }
    __syncthreads();

    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= num_quads) return;

    // Insert 0 bits at target0 and target1 (0 <= target0 < target1)
    int64_t low_mask0 = (1LL << target0) - 1LL;
    int64_t tmp = ((q & ~low_mask0) << 1) | (q & low_mask0);
    int64_t low_mask1 = (1LL << target1) - 1LL;
    int64_t base = ((tmp & ~low_mask1) << 1) | (tmp & low_mask1);

    int64_t m0 = 1LL << target0;
    int64_t m1 = 1LL << target1;
    int64_t idx0 = base;
    int64_t idx1 = base | m0;
    int64_t idx2 = base | m1;
    int64_t idx3 = base | m0 | m1;

    float r0 = sv_re[idx0], i0 = sv_im[idx0];
    float r1 = sv_re[idx1], i1 = sv_im[idx1];
    float r2 = sv_re[idx2], i2 = sv_im[idx2];
    float r3 = sv_re[idx3], i3 = sv_im[idx3];

    if ((base & ctrl_mask) != ctrl_mask) {
        out_re[idx0] = r0; out_im[idx0] = i0;
        out_re[idx1] = r1; out_im[idx1] = i1;
        out_re[idx2] = r2; out_im[idx2] = i2;
        out_re[idx3] = r3; out_im[idx3] = i3;
        return;
    }

    int64_t idxs[4] = {idx0, idx1, idx2, idx3};
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const float* gr = sGr + row * 4;
        const float* gi = sGi + row * 4;
        float or_v = gr[0]*r0 - gi[0]*i0 + gr[1]*r1 - gi[1]*i1 + gr[2]*r2 - gi[2]*i2 + gr[3]*r3 - gi[3]*i3;
        float oi_v = gr[0]*i0 + gi[0]*r0 + gr[1]*i1 + gi[1]*r1 + gr[2]*i2 + gi[2]*r2 + gr[3]*i3 + gi[3]*r3;
        out_re[idxs[row]] = or_v;
        out_im[idxs[row]] = oi_v;
    }
}

extern "C" void launch_quantum_statevector_2q_gate(
    const float* sv_re, const float* sv_im,
    const float* gate_re, const float* gate_im,
    float* out_re, float* out_im,
    int64_t N, int target0, int target1, int64_t ctrl_mask,
    cudaStream_t stream)
{
    int64_t num_quads = N >> 2;
    int threads = 256;
    int blocks = (int)((num_quads + threads - 1) / threads);
    quantum_statevector_2q_gate_kernel<<<blocks, threads, 0, stream>>>(
        sv_re, sv_im, gate_re, gate_im, out_re, out_im,
        num_quads, target0, target1, ctrl_mask);
}
