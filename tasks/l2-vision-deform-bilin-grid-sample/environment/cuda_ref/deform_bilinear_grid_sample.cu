// Reference SM90 CUDA implementation inspired by PyTorch GridSampler.cu & BEVFormer
// Channels-last [B, H, W, C] BF16 weighted deformable bilinear grid sampling
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void deform_bilinear_grid_sample_kernel(
    const __nv_bfloat16* __restrict__ feat,
    const float* __restrict__ grid,
    const float* __restrict__ attn_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t B,
    int32_t H,
    int32_t W,
    int32_t C,
    int32_t N,
    int32_t P) {
    const int64_t q = static_cast<int64_t>(blockIdx.x);
    if (q >= static_cast<int64_t>(B) * N) return;
    const int32_t b = static_cast<int32_t>(q / N);

    extern __shared__ float smem[];
    float* s_gx = smem;
    float* s_gy = smem + P;
    float* s_aw = smem + 2 * P;

    for (int32_t p = threadIdx.x; p < P; p += blockDim.x) {
        const int64_t g_off = (q * P + p) * 2;
        s_gx[p] = grid[g_off];
        s_gy[p] = grid[g_off + 1];
        s_aw[p] = attn_weights[q * P + p];
    }
    __syncthreads();

    const __nv_bfloat16* feat_b = feat + static_cast<int64_t>(b) * H * W * C;
    __nv_bfloat16* out_q = out + q * C;

    for (int32_t c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = 0.0f;
        for (int32_t p = 0; p < P; ++p) {
            const float ix = ((s_gx[p] + 1.0f) * static_cast<float>(W) - 1.0f) * 0.5f;
            const float iy = ((s_gy[p] + 1.0f) * static_cast<float>(H) - 1.0f) * 0.5f;
            const float aw = s_aw[p];

            const int32_t ix_nw = static_cast<int32_t>(floorf(ix));
            const int32_t iy_nw = static_cast<int32_t>(floorf(iy));
            const int32_t ix_ne = ix_nw + 1;
            const int32_t iy_ne = iy_nw;
            const int32_t ix_sw = ix_nw;
            const int32_t iy_sw = iy_nw + 1;
            const int32_t ix_se = ix_nw + 1;
            const int32_t iy_se = iy_nw + 1;

            const float nw = (static_cast<float>(ix_se) - ix) * (static_cast<float>(iy_se) - iy);
            const float ne = (ix - static_cast<float>(ix_sw)) * (static_cast<float>(iy_sw) - iy);
            const float sw = (static_cast<float>(ix_ne) - ix) * (iy - static_cast<float>(iy_ne));
            const float se = (ix - static_cast<float>(ix_nw)) * (iy - static_cast<float>(iy_nw));

            float val = 0.0f;
            if (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W) {
                val += nw * __bfloat162float(feat_b[(static_cast<int64_t>(iy_nw) * W + ix_nw) * C + c]);
            }
            if (iy_ne >= 0 && iy_ne < H && ix_ne >= 0 && ix_ne < W) {
                val += ne * __bfloat162float(feat_b[(static_cast<int64_t>(iy_ne) * W + ix_ne) * C + c]);
            }
            if (iy_sw >= 0 && iy_sw < H && ix_sw >= 0 && ix_sw < W) {
                val += sw * __bfloat162float(feat_b[(static_cast<int64_t>(iy_sw) * W + ix_sw) * C + c]);
            }
            if (iy_se >= 0 && iy_se < H && ix_se >= 0 && ix_se < W) {
                val += se * __bfloat162float(feat_b[(static_cast<int64_t>(iy_se) * W + ix_se) * C + c]);
            }
            acc += aw * val;
        }
        out_q[c] = __float2bfloat16(acc);
    }
}

}  // namespace

extern "C" void launch_deform_bilinear_grid_sample_cuda(
    const void* feat,
    const float* grid,
    const float* attn_weights,
    void* out,
    int32_t B,
    int32_t H,
    int32_t W,
    int32_t C,
    int32_t N,
    int32_t P,
    cudaStream_t stream) {
    const int64_t total_q = static_cast<int64_t>(B) * N;
    if (total_q <= 0 || C <= 0) return;
    int32_t threads = (C <= 256) ? ((C + 31) / 32 * 32) : 256;
    if (threads < 32) threads = 32;
    size_t smem_bytes = static_cast<size_t>(3 * P) * sizeof(float);
    deform_bilinear_grid_sample_kernel<<<static_cast<uint32_t>(total_q), threads, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(feat),
        grid, attn_weights,
        reinterpret_cast<__nv_bfloat16*>(out),
        B, H, W, C, N, P);
}
