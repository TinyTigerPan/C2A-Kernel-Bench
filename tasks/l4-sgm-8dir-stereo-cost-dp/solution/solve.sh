#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_D = 256;

class Sgm8DirOracle {
public:
    __aicore__ inline Sgm8DirOracle() {}
    __aicore__ inline void Init(
        GM_ADDR cost_vol, GM_ADDR agg_cost,
        int32_t H, int32_t W, int32_t D, float p1, float p2, int32_t pass_id) {
        this->H = H; this->W = W; this->D = D;
        this->p1 = p1; this->p2 = p2; this->pass_id = pass_id;
        int64_t total = static_cast<int64_t>(H) * W * D;
        costGm.SetGlobalBuffer((__gm__ float*)cost_vol, total);
        aggGm.SetGlobalBuffer((__gm__ float*)agg_cost, total);

        pipe.InitBuffer(costBuf,  MAX_D * sizeof(float));
        pipe.InitBuffer(aggBuf,   MAX_D * sizeof(float));
        pipe.InitBuffer(prevBuf,  MAX_D * sizeof(float));
        pipe.InitBuffer(leftBuf,  MAX_D * sizeof(float));
        pipe.InitBuffer(rightBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(tmpBuf,   MAX_D * sizeof(float));
        pipe.InitBuffer(curBuf,   MAX_D * sizeof(float));
    }

    __aicore__ inline float FindMinUb(LocalTensor<float>& vec, int32_t n) {
        float m = vec.GetValue(0);
        for (int32_t i = 1; i < n; ++i) {
            float v = vec.GetValue(i);
            if (v < m) m = v;
        }
        return m;
    }

    __aicore__ inline void RunScanline(
        int32_t y0, int32_t x0, int32_t dy, int32_t dx, int32_t len, bool overwrite,
        LocalTensor<float>& costLoc, LocalTensor<float>& aggLoc,
        LocalTensor<float>& prevLoc, LocalTensor<float>& leftLoc,
        LocalTensor<float>& rightLoc, LocalTensor<float>& tmpLoc,
        LocalTensor<float>& curLoc) {
        int32_t dAl = ((D + 7) / 8) * 8;
        DataCopyExtParams dCp{1, static_cast<uint32_t>(D * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};

        int32_t y = y0;
        int32_t x = x0;
        int64_t off = (static_cast<int64_t>(y) * W + x) * D;

        // Step 0: L_r(p0, d) = C(p0, d)
        DataCopyPad(prevLoc, costGm[off], dCp, fPad);
        if (!overwrite) {
            DataCopyPad(aggLoc, aggGm[off], dCp, fPad);
        }
        PipeBarrier<PIPE_ALL>();

        if (overwrite) {
            DataCopyPad(aggGm[off], prevLoc, dCp);
        } else {
            Add(aggLoc, aggLoc, prevLoc, dAl);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(aggGm[off], aggLoc, dCp);
        }
        float prev_min = FindMinUb(prevLoc, D);
        PipeBarrier<PIPE_ALL>();

        for (int32_t step = 1; step < len; ++step) {
            y += dy;
            x += dx;
            off = (static_cast<int64_t>(y) * W + x) * D;

            DataCopyPad(costLoc, costGm[off], dCp, fPad);
            if (!overwrite) {
                DataCopyPad(aggLoc, aggGm[off], dCp, fPad);
            }

            // Build shifted disparity vectors in UB
            leftLoc.SetValue(0, 1e30f);
            for (int32_t d = 1; d < D; ++d) {
                leftLoc.SetValue(d, prevLoc.GetValue(d - 1));
            }
            for (int32_t d = 0; d < D - 1; ++d) {
                rightLoc.SetValue(d, prevLoc.GetValue(d + 1));
            }
            rightLoc.SetValue(D - 1, 1e30f);
            PipeBarrier<PIPE_ALL>();

            // Pure vector SGM recurrence
            Adds(leftLoc, leftLoc, p1, dAl);
            Adds(rightLoc, rightLoc, p1, dAl);
            PipeBarrier<PIPE_V>();
            Min(tmpLoc, prevLoc, leftLoc, dAl);
            PipeBarrier<PIPE_V>();
            Min(tmpLoc, tmpLoc, rightLoc, dAl);
            PipeBarrier<PIPE_V>();
            Mins(tmpLoc, tmpLoc, prev_min + p2, dAl);
            PipeBarrier<PIPE_V>();
            Adds(tmpLoc, tmpLoc, -prev_min, dAl);
            PipeBarrier<PIPE_V>();
            Add(curLoc, costLoc, tmpLoc, dAl);
            PipeBarrier<PIPE_ALL>();

            if (overwrite) {
                DataCopyPad(aggGm[off], curLoc, dCp);
            } else {
                Add(aggLoc, aggLoc, curLoc, dAl);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(aggGm[off], aggLoc, dCp);
            }

            // Copy curLoc -> prevLoc and find min_k
            DataCopy(prevLoc, curLoc, dAl);
            PipeBarrier<PIPE_ALL>();
            prev_min = FindMinUb(prevLoc, D);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> costLoc  = costBuf.Get<float>();
        LocalTensor<float> aggLoc   = aggBuf.Get<float>();
        LocalTensor<float> prevLoc  = prevBuf.Get<float>();
        LocalTensor<float> leftLoc  = leftBuf.Get<float>();
        LocalTensor<float> rightLoc = rightBuf.Get<float>();
        LocalTensor<float> tmpLoc   = tmpBuf.Get<float>();
        LocalTensor<float> curLoc   = curBuf.Get<float>();

        if (pass_id == 0) {
            for (int32_t y = coreIdx; y < H; y += coreNum) {
                RunScanline(y, 0, 0, 1, W, true, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
                RunScanline(y, W - 1, 0, -1, W, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
            }
        } else if (pass_id == 1) {
            for (int32_t x = coreIdx; x < W; x += coreNum) {
                RunScanline(0, x, 1, 0, H, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
                RunScanline(H - 1, x, -1, 0, H, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
            }
        } else if (pass_id == 2) {
            int32_t nDiag = H + W - 1;
            for (int32_t k = coreIdx; k < nDiag; k += coreNum) {
                int32_t y0 = (k < W) ? 0 : (k - W + 1);
                int32_t x0 = (k < W) ? k : 0;
                int32_t len = (H - y0 < W - x0) ? (H - y0) : (W - x0);
                int32_t y1 = y0 + len - 1;
                int32_t x1 = x0 + len - 1;
                RunScanline(y0, x0, 1, 1, len, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
                RunScanline(y1, x1, -1, -1, len, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
            }
        } else {
            int32_t nDiag = H + W - 1;
            for (int32_t k = coreIdx; k < nDiag; k += coreNum) {
                int32_t y0 = (k < W) ? 0 : (k - W + 1);
                int32_t x0 = (k < W) ? k : (W - 1);
                int32_t len = (H - y0 < x0 + 1) ? (H - y0) : (x0 + 1);
                int32_t y1 = y0 + len - 1;
                int32_t x1 = x0 - (len - 1);
                RunScanline(y0, x0, 1, -1, len, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
                RunScanline(y1, x1, -1, 1, len, false, costLoc, aggLoc, prevLoc, leftLoc, rightLoc, tmpLoc, curLoc);
            }
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> costBuf, aggBuf, prevBuf, leftBuf, rightBuf, tmpBuf, curBuf;
    GlobalTensor<float> costGm, aggGm;
    int32_t H, W, D, pass_id;
    float p1, p2;
};

extern "C" __global__ __aicore__ void sgm_8dir_pass_kernel(
    GM_ADDR cost_vol, GM_ADDR agg_cost,
    int32_t H, int32_t W, int32_t D, float p1, float p2, int32_t pass_id) {
    Sgm8DirOracle op;
    op.Init(cost_vol, agg_cost, H, W, D, p1, p2, pass_id);
    op.Process();
}

void launch_sgm_8dir_stereo_cost_dp(
    uint32_t blockDim, void* stream,
    void* cost_vol, void* agg_cost,
    int32_t H, int32_t W, int32_t D, float p1, float p2) {
    for (int32_t pass_id = 0; pass_id < 4; ++pass_id) {
        sgm_8dir_pass_kernel<<<blockDim, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(cost_vol), reinterpret_cast<uint8_t*>(agg_cost),
            H, W, D, p1, p2, pass_id);
    }
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def sgm_8dir_stereo_cost_dp(
    cost_vol: torch.Tensor,
    p1: float,
    p2: float,
) -> torch.Tensor:
    return c2a_ext.sgm_8dir_stereo_cost_dp(
        cost_vol.contiguous(),
        float(p1),
        float(p2),
    )
SOL_EOF

bash build.sh
