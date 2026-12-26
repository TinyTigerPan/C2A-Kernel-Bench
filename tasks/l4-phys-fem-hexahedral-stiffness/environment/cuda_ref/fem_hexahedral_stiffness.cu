#include <cuda_runtime.h>
#include <stdint.h>

// Native CUDA sm_90 Matrix-Free 3D Hexahedral Spectral Element Stiffness Operator
// Inspired by CEED/libCEED (backends/cuda-gen/ceed-cuda-gen-operator-build.cpp)
// 1 threadblock per element; shared memory holds B_1d, D_1d and intermediate 3D slabs.

template <int MAX_PQ>
__global__ void fem_hexahedral_stiffness_kernel(
    const float* __restrict__ u_elem,   // [E, P, P, P]
    const float* __restrict__ B_1d,     // [Q, P]
    const float* __restrict__ D_1d,     // [Q, P]
    const float* __restrict__ q_data,   // [E, Q, Q, Q, 6]
    float* __restrict__ v_elem,         // [E, P, P, P]
    int E, int P, int Q)
{
    int e = blockIdx.x;
    if (e >= E) return;

    __shared__ float sB[MAX_PQ * MAX_PQ];
    __shared__ float sD[MAX_PQ * MAX_PQ];
    __shared__ float sU[MAX_PQ * MAX_PQ * MAX_PQ];
    __shared__ float sTmp0[MAX_PQ * MAX_PQ * MAX_PQ];
    __shared__ float sTmp1[MAX_PQ * MAX_PQ * MAX_PQ];
    __shared__ float sTmp2[MAX_PQ * MAX_PQ * MAX_PQ];
    __shared__ float sFr[MAX_PQ * MAX_PQ * MAX_PQ];
    __shared__ float sFs[MAX_PQ * MAX_PQ * MAX_PQ];
    __shared__ float sFt[MAX_PQ * MAX_PQ * MAX_PQ];

    int tid = threadIdx.x;
    int nt = blockDim.x;
    int P3 = P * P * P;
    int Q3 = Q * Q * Q;
    int QP = Q * P;

    for (int idx = tid; idx < QP; idx += nt) {
        sB[idx] = B_1d[idx];
        sD[idx] = D_1d[idx];
    }
    const float* u_e = u_elem + (size_t)e * P3;
    for (int idx = tid; idx < P3; idx += nt) {
        sU[idx] = u_e[idx];
    }
    __syncthreads();

    // 1. Axis 2 (c -> k): uB[a,b,k], uD[a,b,k] of size P*P*Q
    int PPQ = P * P * Q;
    for (int idx = tid; idx < PPQ; idx += nt) {
        int k = idx % Q;
        int ab = idx / Q;
        const float* u_ab = sU + ab * P;
        const float* b_k = sB + k * P;
        const float* d_k = sD + k * P;
        float vb = 0.0f, vd = 0.0f;
        for (int c = 0; c < P; ++c) {
            float uc = u_ab[c];
            vb += b_k[c] * uc;
            vd += d_k[c] * uc;
        }
        sTmp0[idx] = vb; // uB
        sTmp1[idx] = vd; // uD
    }
    __syncthreads();

    // 2. Axis 1 (b -> j): uBB, uDB, uBD of size P*Q*Q
    int PQQ = P * Q * Q;
    for (int idx = tid; idx < PQQ; idx += nt) {
        int k = idx % Q;
        int j = (idx / Q) % Q;
        int a = idx / (Q * Q);
        const float* b_j = sB + j * P;
        const float* d_j = sD + j * P;
        float vbb = 0.0f, vdb = 0.0f, vbd = 0.0f;
        for (int b = 0; b < P; ++b) {
            int off = (a * P + b) * Q + k;
            float ub = sTmp0[off];
            float ud = sTmp1[off];
            float bj = b_j[b];
            float dj = d_j[b];
            vbb += bj * ub;
            vdb += dj * ub;
            vbd += bj * ud;
        }
        sFr[idx] = vbb; // uBB
        sFs[idx] = vdb; // uDB
        sFt[idx] = vbd; // uBD
    }
    __syncthreads();

    // 3. Axis 0 (a -> i) + Quadrature 3x3 symmetric tensor q_data
    const float* q_e = q_data + (size_t)e * Q3 * 6;
    for (int idx = tid; idx < Q3; idx += nt) {
        int k = idx % Q;
        int j = (idx / Q) % Q;
        int i = idx / (Q * Q);
        const float* b_i = sB + i * P;
        const float* d_i = sD + i * P;
        float dur = 0.0f, dus = 0.0f, dut = 0.0f;
        for (int a = 0; a < P; ++a) {
            int off = (a * Q + j) * Q + k;
            float bi = b_i[a];
            float di = d_i[a];
            dur += di * sFr[off];
            dus += bi * sFs[off];
            dut += bi * sFt[off];
        }
        const float* g = q_e + idx * 6;
        float g00 = g[0], g01 = g[1], g02 = g[2];
        float g11 = g[3], g12 = g[4], g22 = g[5];
        sTmp0[idx] = g00 * dur + g01 * dus + g02 * dut; // f_r
        sTmp1[idx] = g01 * dur + g11 * dus + g12 * dut; // f_s
        sTmp2[idx] = g02 * dur + g12 * dus + g22 * dut; // f_t
    }
    __syncthreads();

    // 4. Transpose Axis 0 (i -> a): t0, t1, t2 of size P*Q*Q
    for (int idx = tid; idx < PQQ; idx += nt) {
        int k = idx % Q;
        int j = (idx / Q) % Q;
        int a = idx / (Q * Q);
        float vt0 = 0.0f, vt1 = 0.0f, vt2 = 0.0f;
        for (int i = 0; i < Q; ++i) {
            int off = (i * Q + j) * Q + k;
            float bi = sB[i * P + a];
            float di = sD[i * P + a];
            vt0 += di * sTmp0[off];
            vt1 += bi * sTmp1[off];
            vt2 += bi * sTmp2[off];
        }
        sFr[idx] = vt0;
        sFs[idx] = vt1;
        sFt[idx] = vt2;
    }
    __syncthreads();

    // 5. Transpose Axis 1 (j -> b): sB_out, sD_out of size P*P*Q
    for (int idx = tid; idx < PPQ; idx += nt) {
        int k = idx % Q;
        int b = (idx / Q) % P;
        int a = idx / (P * Q);
        float vsb = 0.0f, vsd = 0.0f;
        for (int j = 0; j < Q; ++j) {
            int off = (a * Q + j) * Q + k;
            float bj = sB[j * P + b];
            float dj = sD[j * P + b];
            vsb += bj * sFr[off] + dj * sFs[off];
            vsd += bj * sFt[off];
        }
        sTmp0[idx] = vsb;
        sTmp1[idx] = vsd;
    }
    __syncthreads();

    // 6. Transpose Axis 2 (k -> c): v_elem of size P*P*P
    float* v_e = v_elem + (size_t)e * P3;
    for (int idx = tid; idx < P3; idx += nt) {
        int c = idx % P;
        int ab = idx / P;
        float vv = 0.0f;
        for (int k = 0; k < Q; ++k) {
            int off = ab * Q + k;
            vv += sB[k * P + c] * sTmp0[off] + sD[k * P + c] * sTmp1[off];
        }
        v_e[idx] = vv;
    }
}

extern "C" void launch_fem_hexahedral_stiffness(
    const float* u_elem, const float* B_1d, const float* D_1d,
    const float* q_data, float* v_elem,
    int E, int P, int Q, cudaStream_t stream)
{
    int threads = 256;
    if (P <= 8 && Q <= 8) {
        fem_hexahedral_stiffness_kernel<8><<<E, threads, 0, stream>>>(
            u_elem, B_1d, D_1d, q_data, v_elem, E, P, Q);
    }
}
