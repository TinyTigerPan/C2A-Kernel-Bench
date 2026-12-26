#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// C0-continuous Kaiser-Bessel window of radius a=1.5:
// I0(t) = 1 + t^2/4 + t^4/64 + t^6/2304, w(delta) = (I0(alpha*sqrt(1-r^2)) - 1) / (I0(alpha) - 1)
// Vanishes cleanly at |delta| = 1.5 so nearest-center tie-breaking at half-integers is exact!
__device__ __forceinline__ float kb_weight(float delta, float alpha2, float inv_denom) {
    float r = delta * (1.0f / 1.5f);
    float arg = 1.0f - r * r;
    if (arg <= 0.0f) return 0.0f;
    float t2 = alpha2 * arg;
    float i0_m1 = t2 * (0.25f + t2 * (0.015625f + t2 * (1.0f / 2304.0f)));
    return i0_m1 * inv_denom;
}

__global__ void cryoem_fourier_slice_kernel(
    const float* __restrict__ vol_re,
    const float* __restrict__ vol_im,
    const float* __restrict__ rot_mats,
    const float* __restrict__ ctf,
    float* __restrict__ slice_re,
    float* __restrict__ slice_im,
    int B, int D, int S, float alpha2, float inv_denom) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (u >= S || v >= S || b >= B) return;

    const float* R = rot_mats + b * 9;
    float fu = (float)u - 0.5f * (float)S;
    float fv = (float)v - 0.5f * (float)S;
    float halfD = 0.5f * (float)D;

    float px = R[0] * fu + R[1] * fv + halfD;
    float py = R[3] * fu + R[4] * fv + halfD;
    float pz = R[6] * fu + R[7] * fv + halfD;

    int ix0 = (int)floorf(px + 0.5f);
    int iy0 = (int)floorf(py + 0.5f);
    int iz0 = (int)floorf(pz + 0.5f);

    float wx[3], wy[3], wz[3];
    #pragma unroll
    for (int d = -1; d <= 1; ++d) {
        wx[d + 1] = kb_weight(px - (float)(ix0 + d), alpha2, inv_denom);
        wy[d + 1] = kb_weight(py - (float)(iy0 + d), alpha2, inv_denom);
        wz[d + 1] = kb_weight(pz - (float)(iz0 + d), alpha2, inv_denom);
    }

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    int strideZ = D * D;
    #pragma unroll
    for (int dz = -1; dz <= 1; ++dz) {
        int gz = iz0 + dz;
        if (gz < 0 || gz >= D) continue;
        float wzv = wz[dz + 1];
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int gy = iy0 + dy;
            if (gy < 0 || gy >= D) continue;
            float wyz = wzv * wy[dy + 1];
            int rowBase = gz * strideZ + gy * D;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                int gx = ix0 + dx;
                if (gx < 0 || gx >= D) continue;
                float w = wyz * wx[dx + 1];
                int idx = rowBase + gx;
                acc_re = fmaf(w, vol_re[idx], acc_re);
                acc_im = fmaf(w, vol_im[idx], acc_im);
            }
        }
    }

    size_t outIdx = ((size_t)b * S + v) * S + u;
    float c = ctf[outIdx];
    slice_re[outIdx] = acc_re * c;
    slice_im[outIdx] = acc_im * c;
}

extern "C" void launch_cryoem_fourier_slice(
    const float* vol_re, const float* vol_im, const float* rot_mats, const float* ctf,
    float* slice_re, float* slice_im,
    int B, int D, int S, float kb_alpha, cudaStream_t stream) {
    float alpha2 = kb_alpha * kb_alpha;
    float denom = alpha2 * (0.25f + alpha2 * (0.015625f + alpha2 * (1.0f / 2304.0f)));
    float inv_denom = 1.0f / denom;
    dim3 block(16, 16, 1);
    dim3 grid((S + 15) / 16, (S + 15) / 16, B);
    cryoem_fourier_slice_kernel<<<grid, block, 0, stream>>>(
        vol_re, vol_im, rot_mats, ctf, slice_re, slice_im, B, D, S, alpha2, inv_denom);
}
