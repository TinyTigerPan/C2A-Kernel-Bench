#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr int32_t kTileW = 1024;
constexpr int32_t kMaxFinalTile = 256;

class BatchedJacobi9PtKernel {
public:
    __aicore__ inline BatchedJacobi9PtKernel() {}

    __aicore__ inline void Init(
        GM_ADDR u_gm, GM_ADDR rhs_gm, GM_ADDR u_new_gm, GM_ADDR partial_sq_gm,
        int32_t B_, int32_t H_, int32_t W_, float omega_, int32_t num_cores_) {
        B = B_;
        H = H_;
        W = W_;
        omega = omega_;
        numCores = num_cores_;
        planeStride = static_cast<uint64_t>(H) * W;

        uint64_t totalElems = static_cast<uint64_t>(B) * planeStride;
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u_gm), totalElems);
        rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rhs_gm), totalElems);
        uNewGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u_new_gm), totalElems);
        partialSqGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_sq_gm), static_cast<uint64_t>(B) * numCores);

        pipe.InitBuffer(tLBuf, kTileW * sizeof(float));
        pipe.InitBuffer(tCBuf, kTileW * sizeof(float));
        pipe.InitBuffer(tRBuf, kTileW * sizeof(float));
        pipe.InitBuffer(mLBuf, kTileW * sizeof(float));
        pipe.InitBuffer(mCBuf, kTileW * sizeof(float));
        pipe.InitBuffer(mRBuf, kTileW * sizeof(float));
        pipe.InitBuffer(bLBuf, kTileW * sizeof(float));
        pipe.InitBuffer(bCBuf, kTileW * sizeof(float));
        pipe.InitBuffer(bRBuf, kTileW * sizeof(float));
        pipe.InitBuffer(rhsBuf, kTileW * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(scBuf, 16 * sizeof(float));
    }

    __aicore__ inline void FlushBatchSq(int32_t b, int32_t coreIdx, float sq, LocalTensor<float>& scLocal) {
        if (b < 0) return;
        scLocal.SetValue(0, sq);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp1{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(partialSqGm[static_cast<uint64_t>(b) * numCores + coreIdx], scLocal, cp1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> tL = tLBuf.Get<float>();
        LocalTensor<float> tC = tCBuf.Get<float>();
        LocalTensor<float> tR = tRBuf.Get<float>();
        LocalTensor<float> mL = mLBuf.Get<float>();
        LocalTensor<float> mC = mCBuf.Get<float>();
        LocalTensor<float> mR = mRBuf.Get<float>();
        LocalTensor<float> bL = bLBuf.Get<float>();
        LocalTensor<float> bC = bCBuf.Get<float>();
        LocalTensor<float> bR = bRBuf.Get<float>();
        LocalTensor<float> rV = rhsBuf.Get<float>();
        LocalTensor<float> redLocal = redBuf.Get<float>();
        LocalTensor<float> scLocal = scBuf.Get<float>();

        DataCopyPadExtParams<float> pad0{false, 0, 0, 0.0f};
        DataCopyExtParams cp1{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};

        int64_t totalRows = static_cast<int64_t>(B) * H;
        int64_t rowsPerCore = (totalRows + coreNum - 1) / coreNum;
        int64_t rStart = static_cast<int64_t>(coreIdx) * rowsPerCore;
        int64_t rEnd = rStart + rowsPerCore;
        if (rEnd > totalRows) rEnd = totalRows;

        const float c_jac = omega * 0.05f;
        const float c_self = 1.0f - omega;

        int32_t curB = -1;
        float batchSq = 0.0f;

        for (int64_t r = rStart; r < rEnd; ++r) {
            int32_t b = static_cast<int32_t>(r / H);
            int32_t y = static_cast<int32_t>(r % H);
            if (b != curB) {
                FlushBatchSq(curB, coreIdx, batchSq, scLocal);
                curB = b;
                batchSq = 0.0f;
            }

            uint64_t rowOff = static_cast<uint64_t>(b) * planeStride + static_cast<uint64_t>(y) * W;

            if (y == 0 || y == H - 1 || W < 3) {
                for (int32_t xOff = 0; xOff < W; xOff += kTileW) {
                    int32_t len = (W - xOff < kTileW) ? (W - xOff) : kTileW;
                    DataCopyExtParams cpRow{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                    DataCopyPad(mC, uGm[rowOff + xOff], cpRow, pad0);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyPad(uNewGm[rowOff + xOff], mC, cpRow);
                    PipeBarrier<PIPE_ALL>();
                }
                continue;
            }

            uint64_t topOff = rowOff - W;
            uint64_t botOff = rowOff + W;
            int32_t interiorW = W - 2;

            for (int32_t xOff = 0; xOff < interiorW; xOff += kTileW) {
                int32_t len = (interiorW - xOff < kTileW) ? (interiorW - xOff) : kTileW;
                int32_t alignedLen = ((len + 7) / 8) * 8;
                int32_t x0 = 1 + xOff;

                DataCopyExtParams cpSeg{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                DataCopyPad(tL, uGm[topOff + x0 - 1], cpSeg, pad0);
                DataCopyPad(tC, uGm[topOff + x0],     cpSeg, pad0);
                DataCopyPad(tR, uGm[topOff + x0 + 1], cpSeg, pad0);
                DataCopyPad(mL, uGm[rowOff + x0 - 1], cpSeg, pad0);
                DataCopyPad(mC, uGm[rowOff + x0],     cpSeg, pad0);
                DataCopyPad(mR, uGm[rowOff + x0 + 1], cpSeg, pad0);
                DataCopyPad(bL, uGm[botOff + x0 - 1], cpSeg, pad0);
                DataCopyPad(bC, uGm[botOff + x0],     cpSeg, pad0);
                DataCopyPad(bR, uGm[botOff + x0 + 1], cpSeg, pad0);
                DataCopyPad(rV, rhsGm[rowOff + x0],   cpSeg, pad0);
                PipeBarrier<PIPE_ALL>();

                float leftBc = (xOff == 0) ? mL.GetValue(0) : 0.0f;
                float rightBc = (xOff + len == interiorW) ? mR.GetValue(len - 1) : 0.0f;

                // Cardinal sum -> tC
                Add(tC, tC, bC, alignedLen);
                PipeBarrier<PIPE_V>();
                Add(tC, tC, mL, alignedLen);
                PipeBarrier<PIPE_V>();
                Add(tC, tC, mR, alignedLen);
                PipeBarrier<PIPE_V>();

                // Diagonal sum -> tL
                Add(tL, tL, tR, alignedLen);
                PipeBarrier<PIPE_V>();
                Add(tL, tL, bL, alignedLen);
                PipeBarrier<PIPE_V>();
                Add(tL, tL, bR, alignedLen);
                PipeBarrier<PIPE_V>();

                // u_new -> tL
                Axpy(tL, tC, 4.0f, alignedLen);
                PipeBarrier<PIPE_V>();
                Add(tL, tL, rV, alignedLen);
                PipeBarrier<PIPE_V>();
                Muls(tL, tL, c_jac, alignedLen);
                PipeBarrier<PIPE_V>();
                Axpy(tL, mC, c_self, alignedLen);
                PipeBarrier<PIPE_ALL>();

                // Store interior u_new + left/right Dirichlet boundaries (distinct 32B-aligned slots)
                if (xOff == 0) scLocal.SetValue(0, leftBc);
                if (xOff + len == interiorW) scLocal.SetValue(8, rightBc);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(uNewGm[rowOff + x0], tL, cpSeg);
                if (xOff == 0) {
                    DataCopyPad(uNewGm[rowOff], scLocal[0], cp1);
                }
                if (xOff + len == interiorW) {
                    DataCopyPad(uNewGm[rowOff + W - 1], scLocal[8], cp1);
                }

                // Residual diff^2 -> tR (reuse bL as workLocal)
                Sub(tR, tL, mC, alignedLen);
                PipeBarrier<PIPE_V>();
                Mul(tR, tR, tR, alignedLen);
                PipeBarrier<PIPE_ALL>();
                if (alignedLen > len) {
                    for (int32_t p = len; p < alignedLen; ++p) {
                        tR.SetValue(p, 0.0f);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                ReduceSum(redLocal, tR, bL, alignedLen);
                PipeBarrier<PIPE_ALL>();
                batchSq += redLocal.GetValue(0);
            }
        }
        FlushBatchSq(curB, coreIdx, batchSq, scLocal);
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tLBuf, tCBuf, tRBuf, mLBuf, mCBuf, mRBuf, bLBuf, bCBuf, bRBuf, rhsBuf, redBuf, scBuf;
    GlobalTensor<float> uGm, rhsGm, uNewGm, partialSqGm;
    int32_t B, H, W, numCores;
    float omega;
    uint64_t planeStride;
};

class FinalizeResidualKernel {
public:
    __aicore__ inline FinalizeResidualKernel() {}

    __aicore__ inline void Init(GM_ADDR partial_sq_gm, GM_ADDR res_l2_gm, int32_t B_, int32_t num_cores_) {
        B = B_;
        numCores = num_cores_;
        partialSqGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_sq_gm), static_cast<uint64_t>(B) * numCores);
        resL2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(res_l2_gm), static_cast<uint64_t>(B));

        pipe.InitBuffer(inBuf, 128 * sizeof(float));
        pipe.InitBuffer(outBuf, kMaxFinalTile * sizeof(float));
    }

    __aicore__ inline void Process() {
        LocalTensor<float> inLocal = inBuf.Get<float>();
        LocalTensor<float> outLocal = outBuf.Get<float>();
        DataCopyExtParams cpRow{1, static_cast<uint32_t>(numCores * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad0{false, 0, 0, 0.0f};

        for (int32_t b0 = 0; b0 < B; b0 += kMaxFinalTile) {
            int32_t bLen = (B - b0 < kMaxFinalTile) ? (B - b0) : kMaxFinalTile;
            int32_t bAligned = ((bLen + 7) / 8) * 8;
            for (int32_t i = 0; i < bLen; ++i) {
                DataCopyPad(inLocal, partialSqGm[static_cast<uint64_t>(b0 + i) * numCores], cpRow, pad0);
                PipeBarrier<PIPE_ALL>();
                float sum = 0.0f;
                for (int32_t c = 0; c < numCores; ++c) {
                    sum += inLocal.GetValue(c);
                }
                outLocal.SetValue(i, sum);
            }
            for (int32_t i = bLen; i < bAligned; ++i) {
                outLocal.SetValue(i, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Sqrt(outLocal, outLocal, bAligned);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cpOut{1, static_cast<uint32_t>(bLen * sizeof(float)), 0, 0, 0};
            DataCopyPad(resL2Gm[b0], outLocal, cpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf;
    GlobalTensor<float> partialSqGm, resL2Gm;
    int32_t B, numCores;
};

}  // namespace

extern "C" __global__ __aicore__ void batched_jacobi_9pt_kernel(
    GM_ADDR u_gm, GM_ADDR rhs_gm, GM_ADDR u_new_gm, GM_ADDR partial_sq_gm,
    int32_t B, int32_t H, int32_t W, float omega, int32_t num_cores) {
    BatchedJacobi9PtKernel op;
    op.Init(u_gm, rhs_gm, u_new_gm, partial_sq_gm, B, H, W, omega, num_cores);
    op.Process();
}

extern "C" __global__ __aicore__ void finalize_jacobi_res_kernel(
    GM_ADDR partial_sq_gm, GM_ADDR res_l2_gm, int32_t B, int32_t num_cores) {
    FinalizeResidualKernel op;
    op.Init(partial_sq_gm, res_l2_gm, B, num_cores);
    op.Process();
}

void launch_batched_jacobi_9pt(
    uint32_t blockDim, void* stream,
    void* u, void* rhs, void* u_new, void* partial_sq, void* res_l2,
    int32_t B, int32_t H, int32_t W, float omega) {
    batched_jacobi_9pt_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(u),
        reinterpret_cast<uint8_t*>(rhs),
        reinterpret_cast<uint8_t*>(u_new),
        reinterpret_cast<uint8_t*>(partial_sq),
        B, H, W, omega, static_cast<int32_t>(blockDim));
    finalize_jacobi_res_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(partial_sq),
        reinterpret_cast<uint8_t*>(res_l2),
        B, static_cast<int32_t>(blockDim));
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>
#include <tuple>

void launch_batched_jacobi_9pt(
    uint32_t blockDim, void* stream,
    void* u, void* rhs, void* u_new, void* partial_sq, void* res_l2,
    int32_t B, int32_t H, int32_t W, float omega);

std::tuple<at::Tensor, at::Tensor> batched_jacobi_9pt_residual(
    at::Tensor u, at::Tensor rhs, double omega) {
    TORCH_CHECK(u.dim() == 3 && u.scalar_type() == at::ScalarType::Float,
                "u must be 3D float32 tensor [B, H, W]");
    TORCH_CHECK(rhs.dim() == 3 && rhs.sizes() == u.sizes() && rhs.scalar_type() == at::ScalarType::Float,
                "rhs must match u shape and dtype");

    int32_t B = static_cast<int32_t>(u.size(0));
    int32_t H = static_cast<int32_t>(u.size(1));
    int32_t W = static_cast<int32_t>(u.size(2));

    at::Tensor u_new = at::empty_like(u);
    at::Tensor res_l2 = at::empty({B}, u.options());
    if (B == 0) {
        return std::make_tuple(u_new, res_l2);
    }
    if (H == 0 || W == 0) {
        res_l2.zero_();
        return std::make_tuple(u_new, res_l2);
    }

    int64_t aiv_num = 40;
    aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
    uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
    int64_t total_rows = static_cast<int64_t>(B) * H;
    if (total_rows < static_cast<int64_t>(block_num)) {
        block_num = static_cast<uint32_t>(total_rows);
    }

    at::Tensor u_c = u.contiguous();
    at::Tensor rhs_c = rhs.contiguous();
    at::Tensor partial_sq = at::zeros({B, static_cast<int64_t>(block_num)}, u.options());

    void* u_ptr = u_c.data_ptr();
    void* r_ptr = rhs_c.data_ptr();
    void* un_ptr = u_new.data_ptr();
    void* ps_ptr = partial_sq.data_ptr();
    void* rl_ptr = res_l2.data_ptr();
    float om_f = static_cast<float>(omega);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_batched_jacobi_9pt_residual");
    cmd.SetCustomHandler([stream, block_num, u_ptr, r_ptr, un_ptr, ps_ptr, rl_ptr, B, H, W, om_f]() -> int {
        launch_batched_jacobi_9pt(block_num, stream, u_ptr, r_ptr, un_ptr, ps_ptr, rl_ptr, B, H, W, om_f);
        return 0;
    });
    cmd.Run();
    return std::make_tuple(u_new, res_l2);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("batched_jacobi_9pt_residual", &batched_jacobi_9pt_residual,
          "Ascend C Batched 2D 9-Point Jacobi Stencil + Fused L2 Residual");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def batched_jacobi_9pt_residual(
    u: torch.Tensor,
    rhs: torch.Tensor,
    omega: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.batched_jacobi_9pt_residual(
        u.contiguous(), rhs.contiguous(), float(omega)
    )
SOL_EOF

bash /workspace/build.sh
python3 /workspace/dev_bench.py
