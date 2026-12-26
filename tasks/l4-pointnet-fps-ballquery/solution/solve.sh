#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline for PointNet++ FPS + 3D Ball-Query:
// Kernel 1 (FPS): Loads entire [N, 3] point cloud once into SoA UB (px, py, pz: 96 KB)
//   + minDist (32 KB), runs all M iterations fully in UB using vectorized Adds/Mul/Add/Min
//   and ReduceMax + exact smaller-index tie-breaking (zero HBM reloads!).
// Kernel 2 (BallQuery): Contiguously partitions B*M centroids across all 40 AI Cores,
//   caches SoA [N, 3] in UB once per batch, runs vectorized distance in chunks of 1024
//   with early exit once max_nbr neighbors are found.
constexpr int32_t MAX_N = 8192;
constexpr int32_t FPS_TN = 2048;
constexpr int32_t BQ_TN = 1024;
constexpr int32_t LOAD_CHUNK = 256;

class PointNetFPSOracle {
public:
    __aicore__ inline PointNetFPSOracle() {}
    __aicore__ inline void Init(GM_ADDR xyz, GM_ADDR centroids, int32_t B, int32_t N, int32_t M) {
        xyzGm.SetGlobalBuffer((__gm__ float*)xyz, static_cast<int64_t>(B) * N * 3);
        cenGm.SetGlobalBuffer((__gm__ int32_t*)centroids, static_cast<int64_t>(B) * M);
        this->B = B; this->N = N; this->M = M;

        pipe.InitBuffer(pxBuf, MAX_N * sizeof(float));                  // 32 KB
        pipe.InitBuffer(pyBuf, MAX_N * sizeof(float));                  // 32 KB
        pipe.InitBuffer(pzBuf, MAX_N * sizeof(float));                  // 32 KB
        pipe.InitBuffer(minDistBuf, MAX_N * sizeof(float));             // 32 KB
        pipe.InitBuffer(tmpBuf, FPS_TN * sizeof(float));                // 8 KB
        pipe.InitBuffer(distBuf, FPS_TN * sizeof(float));               // 8 KB
        pipe.InitBuffer(chunkBuf, LOAD_CHUNK * 3 * sizeof(float));      // 3 KB
        pipe.InitBuffer(workBuf, 256 * sizeof(float));                  // 1 KB
        pipe.InitBuffer(redBuf, 64 * sizeof(float));                    // 256 B
        pipe.InitBuffer(outIdxBuf, 1024 * sizeof(int32_t));             // 4 KB
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> pxL = pxBuf.Get<float>();
        LocalTensor<float> pyL = pyBuf.Get<float>();
        LocalTensor<float> pzL = pzBuf.Get<float>();
        LocalTensor<float> minDistL = minDistBuf.Get<float>();
        LocalTensor<float> tmpL = tmpBuf.Get<float>();
        LocalTensor<float> distL = distBuf.Get<float>();
        LocalTensor<float> chunkL = chunkBuf.Get<float>();
        LocalTensor<float> workL = workBuf.Get<float>();
        LocalTensor<float> redL = redBuf.Get<float>();
        LocalTensor<int32_t> outIdxL = outIdxBuf.Get<int32_t>();

        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};

        for (int32_t b = coreIdx; b < B; b += coreNum) {
            int64_t bOff = static_cast<int64_t>(b) * N * 3;
            for (int32_t j0 = 0; j0 < N; j0 += LOAD_CHUNK) {
                int32_t cnt = (j0 + LOAD_CHUNK <= N) ? LOAD_CHUNK : (N - j0);
                DataCopyExtParams dp{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                DataCopyPad(chunkL, xyzGm[bOff + static_cast<int64_t>(j0) * 3], dp, padF);
                PipeBarrier<PIPE_ALL>();
                for (int32_t t = 0; t < cnt; ++t) {
                    pxL.SetValue(j0 + t, chunkL.GetValue(t * 3 + 0));
                    pyL.SetValue(j0 + t, chunkL.GetValue(t * 3 + 1));
                    pzL.SetValue(j0 + t, chunkL.GetValue(t * 3 + 2));
                }
            }
            Duplicate(minDistL, 1e38f, N);
            PipeBarrier<PIPE_ALL>();

            int32_t cur = 0;
            outIdxL.SetValue(0, 0);
            for (int32_t s = 0; s < M; ++s) {
                float cx = pxL.GetValue(cur);
                float cy = pyL.GetValue(cur);
                float cz = pzL.GetValue(cur);
                float bestVal = -1.0f;
                int32_t bestIdx = 0;

                for (int32_t j0 = 0; j0 < N; j0 += FPS_TN) {
                    int32_t cnt = (j0 + FPS_TN <= N) ? FPS_TN : (N - j0);
                    Adds(tmpL, pxL[j0], -cx, cnt);
                    PipeBarrier<PIPE_V>();
                    Mul(distL, tmpL, tmpL, cnt);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpL, pyL[j0], -cy, cnt);
                    PipeBarrier<PIPE_V>();
                    Mul(tmpL, tmpL, tmpL, cnt);
                    PipeBarrier<PIPE_V>();
                    Add(distL, distL, tmpL, cnt);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpL, pzL[j0], -cz, cnt);
                    PipeBarrier<PIPE_V>();
                    Mul(tmpL, tmpL, tmpL, cnt);
                    PipeBarrier<PIPE_V>();
                    Add(distL, distL, tmpL, cnt);
                    PipeBarrier<PIPE_V>();
                    Min(minDistL[j0], minDistL[j0], distL, cnt);
                    PipeBarrier<PIPE_V>();

                    if (s + 1 < M) {
                        ReduceMax<float>(redL, minDistL[j0], workL, cnt, false);
                        PipeBarrier<PIPE_ALL>();
                        float cMax = redL.GetValue(0);
                        if (cMax > bestVal) {
                            bestVal = cMax;
                            for (int32_t t = 0; t < cnt; ++t) {
                                if (minDistL.GetValue(j0 + t) == cMax) {
                                    bestIdx = j0 + t;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (s + 1 < M) {
                    cur = bestIdx;
                    outIdxL.SetValue(s + 1, cur);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams dpOut{1, static_cast<uint32_t>(M * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(cenGm[static_cast<int64_t>(b) * M], outIdxL, dpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> pxBuf, pyBuf, pzBuf, minDistBuf, tmpBuf, distBuf, chunkBuf, workBuf, redBuf, outIdxBuf;
    GlobalTensor<float> xyzGm;
    GlobalTensor<int32_t> cenGm;
    int32_t B, N, M;
};

class PointNetBallQueryOracle {
public:
    __aicore__ inline PointNetBallQueryOracle() {}
    __aicore__ inline void Init(
        GM_ADDR xyz, GM_ADDR centroids, GM_ADDR ball_idx,
        int32_t B, int32_t N, int32_t M, float radius2, int32_t max_nbr) {
        xyzGm.SetGlobalBuffer((__gm__ float*)xyz, static_cast<int64_t>(B) * N * 3);
        cenGm.SetGlobalBuffer((__gm__ int32_t*)centroids, static_cast<int64_t>(B) * M);
        ballGm.SetGlobalBuffer((__gm__ int32_t*)ball_idx, static_cast<int64_t>(B) * M * max_nbr);
        this->B = B; this->N = N; this->M = M;
        this->radius2 = radius2; this->max_nbr = max_nbr;

        pipe.InitBuffer(pxBuf, MAX_N * sizeof(float));                  // 32 KB
        pipe.InitBuffer(pyBuf, MAX_N * sizeof(float));                  // 32 KB
        pipe.InitBuffer(pzBuf, MAX_N * sizeof(float));                  // 32 KB
        pipe.InitBuffer(tmpBuf, BQ_TN * sizeof(float));                 // 4 KB
        pipe.InitBuffer(distBuf, BQ_TN * sizeof(float));                // 4 KB
        pipe.InitBuffer(chunkBuf, LOAD_CHUNK * 3 * sizeof(float));      // 3 KB
        pipe.InitBuffer(cenBuf, 1024 * sizeof(int32_t));                // 4 KB
        pipe.InitBuffer(outBuf, 64 * sizeof(int32_t));                  // 256 B
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int64_t total = static_cast<int64_t>(B) * M;
        int64_t perCore = (total + coreNum - 1) / coreNum;
        int64_t tStart = static_cast<int64_t>(coreIdx) * perCore;
        int64_t tEnd = tStart + perCore;
        if (tEnd > total) tEnd = total;
        if (tStart >= tEnd) return;

        LocalTensor<float> pxL = pxBuf.Get<float>();
        LocalTensor<float> pyL = pyBuf.Get<float>();
        LocalTensor<float> pzL = pzBuf.Get<float>();
        LocalTensor<float> tmpL = tmpBuf.Get<float>();
        LocalTensor<float> distL = distBuf.Get<float>();
        LocalTensor<float> chunkL = chunkBuf.Get<float>();
        LocalTensor<int32_t> cenL = cenBuf.Get<int32_t>();
        LocalTensor<int32_t> outL = outBuf.Get<int32_t>();

        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyExtParams dpCen{1, static_cast<uint32_t>(M * sizeof(int32_t)), 0, 0, 0};
        DataCopyExtParams dpOut{1, static_cast<uint32_t>(max_nbr * sizeof(int32_t)), 0, 0, 0};

        int32_t loadedB = -1;
        for (int64_t task = tStart; task < tEnd; ++task) {
            int32_t b = static_cast<int32_t>(task / M);
            int32_t s = static_cast<int32_t>(task % M);
            if (b != loadedB) {
                loadedB = b;
                int64_t bOff = static_cast<int64_t>(b) * N * 3;
                for (int32_t j0 = 0; j0 < N; j0 += LOAD_CHUNK) {
                    int32_t cnt = (j0 + LOAD_CHUNK <= N) ? LOAD_CHUNK : (N - j0);
                    DataCopyExtParams dp{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                    DataCopyPad(chunkL, xyzGm[bOff + static_cast<int64_t>(j0) * 3], dp, padF);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t t = 0; t < cnt; ++t) {
                        pxL.SetValue(j0 + t, chunkL.GetValue(t * 3 + 0));
                        pyL.SetValue(j0 + t, chunkL.GetValue(t * 3 + 1));
                        pzL.SetValue(j0 + t, chunkL.GetValue(t * 3 + 2));
                    }
                }
                DataCopyPad(cenL, cenGm[static_cast<int64_t>(b) * M], dpCen, padI);
                PipeBarrier<PIPE_ALL>();
            }

            int32_t c = cenL.GetValue(s);
            float cx = pxL.GetValue(c);
            float cy = pyL.GetValue(c);
            float cz = pzL.GetValue(c);

            int32_t found = 0;
            for (int32_t j0 = 0; j0 < N && found < max_nbr; j0 += BQ_TN) {
                int32_t cnt = (j0 + BQ_TN <= N) ? BQ_TN : (N - j0);
                Adds(tmpL, pxL[j0], -cx, cnt);
                PipeBarrier<PIPE_V>();
                Mul(distL, tmpL, tmpL, cnt);
                PipeBarrier<PIPE_V>();
                Adds(tmpL, pyL[j0], -cy, cnt);
                PipeBarrier<PIPE_V>();
                Mul(tmpL, tmpL, tmpL, cnt);
                PipeBarrier<PIPE_V>();
                Add(distL, distL, tmpL, cnt);
                PipeBarrier<PIPE_V>();
                Adds(tmpL, pzL[j0], -cz, cnt);
                PipeBarrier<PIPE_V>();
                Mul(tmpL, tmpL, tmpL, cnt);
                PipeBarrier<PIPE_V>();
                Add(distL, distL, tmpL, cnt);
                PipeBarrier<PIPE_ALL>();

                for (int32_t t = 0; t < cnt; ++t) {
                    if (distL.GetValue(t) < radius2) {
                        int32_t pt = j0 + t;
                        if (found == 0) {
                            for (int32_t l = 0; l < max_nbr; ++l) outL.SetValue(l, pt);
                        }
                        outL.SetValue(found, pt);
                        ++found;
                        if (found >= max_nbr) break;
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(ballGm[task * max_nbr], outL, dpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> pxBuf, pyBuf, pzBuf, tmpBuf, distBuf, chunkBuf, cenBuf, outBuf;
    GlobalTensor<float> xyzGm;
    GlobalTensor<int32_t> cenGm, ballGm;
    int32_t B, N, M, max_nbr;
    float radius2;
};

extern "C" __global__ __aicore__ void pointnet_fps_kernel(
    GM_ADDR xyz, GM_ADDR centroids, int32_t B, int32_t N, int32_t M) {
    PointNetFPSOracle op;
    op.Init(xyz, centroids, B, N, M);
    op.Process();
}

extern "C" __global__ __aicore__ void pointnet_ballquery_kernel(
    GM_ADDR xyz, GM_ADDR centroids, GM_ADDR ball_idx,
    int32_t B, int32_t N, int32_t M, float radius2, int32_t max_nbr) {
    PointNetBallQueryOracle op;
    op.Init(xyz, centroids, ball_idx, B, N, M, radius2, max_nbr);
    op.Process();
}

void launch_pointnet_fps_ballquery(
    uint32_t fpsBlockDim, uint32_t bqBlockDim, void* stream,
    void* xyz, void* centroids, void* ball_idx,
    int32_t B, int32_t N, int32_t M, float radius2, int32_t max_nbr) {
    pointnet_fps_kernel<<<fpsBlockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(xyz), reinterpret_cast<uint8_t*>(centroids), B, N, M);
    pointnet_ballquery_kernel<<<bqBlockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(xyz), reinterpret_cast<uint8_t*>(centroids),
        reinterpret_cast<uint8_t*>(ball_idx), B, N, M, radius2, max_nbr);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def pointnet_fps_ballquery(
    xyz: torch.Tensor,
    n_sample: int,
    radius: float,
    max_nbr: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    centroids, ball = c2a_ext.pointnet_fps_ballquery(
        xyz.contiguous(), int(n_sample), float(radius), int(max_nbr),
    )
    return centroids, ball
SOL_EOF

bash build.sh
python3 dev_bench.py
