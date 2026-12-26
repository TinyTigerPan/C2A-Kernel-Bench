#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr int32_t kTileC = 256;
constexpr int32_t kMaxP = 64;

class DeformBilinearGridSampleKernel {
public:
    __aicore__ inline DeformBilinearGridSampleKernel() {}

    __aicore__ inline void Init(
        GM_ADDR feat_gm, GM_ADDR grid_gm, GM_ADDR attn_gm, GM_ADDR out_gm,
        int32_t B_, int32_t H_, int32_t W_, int32_t C_, int32_t N_, int32_t P_) {
        B = B_;
        H = H_;
        W = W_;
        C = C_;
        N = N_;
        P = P_;
        totalQ = static_cast<int64_t>(B) * N;

        featGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(feat_gm), static_cast<uint64_t>(B) * H * W * C);
        gridGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grid_gm), static_cast<uint64_t>(totalQ) * P * 2);
        attnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attn_gm), static_cast<uint64_t>(totalQ) * P);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm), static_cast<uint64_t>(totalQ) * C);

        pipe.InitBuffer(gridBuf, (kMaxP * 2 + 16) * sizeof(float));
        pipe.InitBuffer(attnBuf, (kMaxP + 16) * sizeof(float));
        pipe.InitBuffer(cornerBfBuf, 4 * kTileC * sizeof(bfloat16_t));
        pipe.InitBuffer(cornerF32Buf, kTileC * sizeof(float));
        pipe.InitBuffer(accF32Buf, kTileC * sizeof(float));
        pipe.InitBuffer(outBfBuf, kTileC * sizeof(bfloat16_t));
    }

    __aicore__ inline int32_t FastFloor(float x) const {
        int32_t i = static_cast<int32_t>(x);
        return (x < static_cast<float>(i)) ? (i - 1) : i;
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        LocalTensor<float> gridLocal = gridBuf.Get<float>();
        LocalTensor<float> attnLocal = attnBuf.Get<float>();
        LocalTensor<bfloat16_t> cornerBfAll = cornerBfBuf.Get<bfloat16_t>();
        LocalTensor<float> cornerF32 = cornerF32Buf.Get<float>();
        LocalTensor<float> accF32 = accF32Buf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

        DataCopyExtParams cpGrid{1, static_cast<uint32_t>(P * 2 * sizeof(float)), 0, 0, 0};
        DataCopyExtParams cpAttn{1, static_cast<uint32_t>(P * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        DataCopyPadExtParams<bfloat16_t> padBf{false, 0, 0, static_cast<bfloat16_t>(0)};

        const float fW = static_cast<float>(W);
        const float fH = static_cast<float>(H);
        const int64_t batchFeatStride = static_cast<int64_t>(H) * W * C;

        for (int64_t q = coreIdx; q < totalQ; q += coreNum) {
            const int64_t b = q / N;
            const int64_t featBase = b * batchFeatStride;

            DataCopyPad(gridLocal, gridGm[q * P * 2], cpGrid, padF);
            DataCopyPad(attnLocal, attnGm[q * P], cpAttn, padF);
            PipeBarrier<PIPE_ALL>();

            for (int32_t c0 = 0; c0 < C; c0 += kTileC) {
                int32_t cLen = (C - c0 < kTileC) ? (C - c0) : kTileC;
                int32_t cAligned = ((cLen + 15) / 16) * 16;

                Duplicate(accF32, 0.0f, cAligned);
                PipeBarrier<PIPE_V>();

                DataCopyExtParams cpFeat{1, static_cast<uint32_t>(cLen * sizeof(bfloat16_t)), 0, 0, 0};

                for (int32_t p = 0; p < P; ++p) {
                    float gx = gridLocal.GetValue(2 * p);
                    float gy = gridLocal.GetValue(2 * p + 1);
                    float aw = attnLocal.GetValue(p);

                    float ix = ((gx + 1.0f) * fW - 1.0f) * 0.5f;
                    float iy = ((gy + 1.0f) * fH - 1.0f) * 0.5f;

                    int32_t ix_nw = FastFloor(ix);
                    int32_t iy_nw = FastFloor(iy);
                    int32_t ix_ne = ix_nw + 1;
                    int32_t iy_ne = iy_nw;
                    int32_t ix_sw = ix_nw;
                    int32_t iy_sw = iy_nw + 1;
                    int32_t ix_se = ix_nw + 1;
                    int32_t iy_se = iy_nw + 1;

                    float weights[4];
                    weights[0] = aw * (static_cast<float>(ix_se) - ix) * (static_cast<float>(iy_se) - iy);
                    weights[1] = aw * (ix - static_cast<float>(ix_sw)) * (static_cast<float>(iy_sw) - iy);
                    weights[2] = aw * (static_cast<float>(ix_ne) - ix) * (iy - static_cast<float>(iy_ne));
                    weights[3] = aw * (ix - static_cast<float>(ix_nw)) * (iy - static_cast<float>(iy_nw));

                    int32_t cy[4] = {iy_nw, iy_ne, iy_sw, iy_se};
                    int32_t cx[4] = {ix_nw, ix_ne, ix_sw, ix_se};
                    bool valid[4];
                    bool anyValid = false;

                    // Batch all valid corner GM->UB copies before a single barrier
                    for (int k = 0; k < 4; ++k) {
                        valid[k] = (cy[k] >= 0 && cy[k] < H && cx[k] >= 0 && cx[k] < W);
                        if (valid[k]) {
                            anyValid = true;
                            int64_t off = featBase + (static_cast<int64_t>(cy[k]) * W + cx[k]) * C + c0;
                            DataCopyPad(cornerBfAll[k * kTileC], featGm[off], cpFeat, padBf);
                        }
                    }
                    if (!anyValid) continue;
                    PipeBarrier<PIPE_ALL>();

                    for (int k = 0; k < 4; ++k) {
                        if (valid[k]) {
                            Cast(cornerF32, cornerBfAll[k * kTileC], RoundMode::CAST_NONE, cAligned);
                            PipeBarrier<PIPE_V>();
                            Axpy(accF32, cornerF32, weights[k], cAligned);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }

                Cast(outBf, accF32, RoundMode::CAST_RINT, cAligned);
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams cpOut{1, static_cast<uint32_t>(cLen * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(outGm[q * C + c0], outBf, cpOut);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> gridBuf, attnBuf, cornerBfBuf, cornerF32Buf, accF32Buf, outBfBuf;
    GlobalTensor<bfloat16_t> featGm, outGm;
    GlobalTensor<float> gridGm, attnGm;
    int32_t B, H, W, C, N, P;
    int64_t totalQ;
};

}  // namespace

extern "C" __global__ __aicore__ void deform_bilinear_grid_sample_kernel(
    GM_ADDR feat_gm, GM_ADDR grid_gm, GM_ADDR attn_gm, GM_ADDR out_gm,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t N, int32_t P) {
    DeformBilinearGridSampleKernel op;
    op.Init(feat_gm, grid_gm, attn_gm, out_gm, B, H, W, C, N, P);
    op.Process();
}

void launch_deform_bilinear_grid_sample(
    uint32_t blockDim, void* stream,
    void* feat, void* grid, void* attn, void* out,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t N, int32_t P) {
    deform_bilinear_grid_sample_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(feat),
        reinterpret_cast<uint8_t*>(grid),
        reinterpret_cast<uint8_t*>(attn),
        reinterpret_cast<uint8_t*>(out),
        B, H, W, C, N, P);
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>

void launch_deform_bilinear_grid_sample(
    uint32_t blockDim, void* stream,
    void* feat, void* grid, void* attn, void* out,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t N, int32_t P);

at::Tensor deform_bilinear_grid_sample(
    at::Tensor feat, at::Tensor grid, at::Tensor attn_weights) {
    TORCH_CHECK(feat.dim() == 4 && feat.scalar_type() == at::ScalarType::BFloat16,
                "feat must be 4D bfloat16 tensor [B, H, W, C]");
    TORCH_CHECK(grid.dim() == 4 && grid.size(3) == 2 && grid.scalar_type() == at::ScalarType::Float,
                "grid must be 4D float32 tensor [B, N, P, 2]");
    TORCH_CHECK(attn_weights.dim() == 3 && attn_weights.scalar_type() == at::ScalarType::Float,
                "attn_weights must be 3D float32 tensor [B, N, P]");

    int32_t B = static_cast<int32_t>(feat.size(0));
    int32_t H = static_cast<int32_t>(feat.size(1));
    int32_t W = static_cast<int32_t>(feat.size(2));
    int32_t C = static_cast<int32_t>(feat.size(3));
    int32_t N = static_cast<int32_t>(attn_weights.size(1));
    int32_t P = static_cast<int32_t>(attn_weights.size(2));
    TORCH_CHECK(P <= 64, "P must be <= 64");

    at::Tensor out = at::empty({B, N, C}, feat.options());
    int64_t total_q = static_cast<int64_t>(B) * N;
    if (total_q == 0 || C == 0) {
        return out;
    }

    at::Tensor feat_c = feat.contiguous();
    at::Tensor grid_c = grid.contiguous();
    at::Tensor attn_c = attn_weights.contiguous();

    void* f_ptr = feat_c.data_ptr();
    void* g_ptr = grid_c.data_ptr();
    void* a_ptr = attn_c.data_ptr();
    void* o_ptr = out.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_deform_bilinear_grid_sample");
    cmd.SetCustomHandler([stream, f_ptr, g_ptr, a_ptr, o_ptr, B, H, W, C, N, P, total_q]() -> int {
        int64_t aiv_num = 40;
        aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
        uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
        if (total_q < static_cast<int64_t>(block_num)) block_num = static_cast<uint32_t>(total_q);
        launch_deform_bilinear_grid_sample(block_num, stream, f_ptr, g_ptr, a_ptr, o_ptr, B, H, W, C, N, P);
        return 0;
    });
    cmd.Run();
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("deform_bilinear_grid_sample", &deform_bilinear_grid_sample,
          "Ascend C Channels-Last Deformable Bilinear Grid Sample");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def deform_bilinear_grid_sample(
    feat: torch.Tensor,
    grid: torch.Tensor,
    attn_weights: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.deform_bilinear_grid_sample(
        feat.contiguous(), grid.contiguous(), attn_weights.contiguous()
    )
SOL_EOF

bash /workspace/build.sh
python3 /workspace/dev_bench.py
