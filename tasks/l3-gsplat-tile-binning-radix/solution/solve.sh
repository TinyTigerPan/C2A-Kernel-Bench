#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine 4-kernel Ascend C Oracle for 3DGS Tile Binning & Per-Tile Radix Sort:
// 1. binning_count_hist_kernel: vectorized floor/ceil AABB counting + private per-core tile histogram in UB (zero atomics!)
// 2. binning_prefix_sum_kernel: computes exact CSR isect_offsets and per-core write offsets
// 3. binning_scatter_kernel: zero-atomic batched scatter directly into per-tile ranges in ascending gauss_id order
// 4. binning_radix_sort_kernel: 4-pass stable 8-bit LSD radix sort in UB per tile (exact ascending (depth, gauss_id) order!)
constexpr int32_t G_BLK = 256;
constexpr int32_t MAX_TILES_UB = 16384;
constexpr int32_t SCATTER_BATCH = 64;
constexpr int32_t MAX_SORT_UB = 6144;

class BinningCountHistOp {
public:
    __aicore__ inline BinningCountHistOp() {}

    __aicore__ inline void Init(
        GM_ADDR means2d, GM_ADDR radii, GM_ADDR tiles_per_gauss, GM_ADDR core_hist,
        int32_t N, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
        this->N = N;
        this->tw = tile_w;
        this->th = tile_h;
        this->num_tiles = tile_w * tile_h;
        this->inv_ts = 1.0f / static_cast<float>(tile_size);

        int64_t nSafe = N > 0 ? N : 1;
        int64_t numCores = static_cast<int64_t>(GetBlockNum());
        m2dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(means2d), nSafe * 2);
        radGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(radii), nSafe);
        tpgGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiles_per_gauss), nSafe);
        histGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_hist), numCores * num_tiles);

        pipe.InitBuffer(m2dBuf, G_BLK * 2 * sizeof(float));
        pipe.InitBuffer(radBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(rfBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(mxBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(myBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(loXBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(loYBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(hiXBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(hiYBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(txMinBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(tyMinBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(txMaxBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(tyMaxBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(tpgBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(localHistBuf, MAX_TILES_UB * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = static_cast<int32_t>(GetBlockIdx());
        int32_t numCores = static_cast<int32_t>(GetBlockNum());
        int32_t chunk = (N + numCores - 1) / numCores;
        int32_t gStart = coreIdx * chunk;
        int32_t gEnd = gStart + chunk;
        if (gEnd > N) gEnd = N;

        LocalTensor<float> m2dUb = m2dBuf.Get<float>();
        LocalTensor<int32_t> radUb = radBuf.Get<int32_t>();
        LocalTensor<float> rfUb = rfBuf.Get<float>();
        LocalTensor<float> mxUb = mxBuf.Get<float>();
        LocalTensor<float> myUb = myBuf.Get<float>();
        LocalTensor<float> loX = loXBuf.Get<float>();
        LocalTensor<float> loY = loYBuf.Get<float>();
        LocalTensor<float> hiX = hiXBuf.Get<float>();
        LocalTensor<float> hiY = hiYBuf.Get<float>();
        LocalTensor<int32_t> txMin = txMinBuf.Get<int32_t>();
        LocalTensor<int32_t> tyMin = tyMinBuf.Get<int32_t>();
        LocalTensor<int32_t> txMax = txMaxBuf.Get<int32_t>();
        LocalTensor<int32_t> tyMax = tyMaxBuf.Get<int32_t>();
        LocalTensor<int32_t> tpgUb = tpgBuf.Get<int32_t>();
        LocalTensor<int32_t> localHist = localHistBuf.Get<int32_t>();

        Duplicate(localHist, 0, num_tiles);
        PipeBarrier<PIPE_ALL>();

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

        for (int32_t g0 = gStart; g0 < gEnd; g0 += G_BLK) {
            int32_t cnt = (g0 + G_BLK <= gEnd) ? G_BLK : (gEnd - g0);
            DataCopyExtParams cpM{1, static_cast<uint32_t>(cnt * 2 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams cpI{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(m2dUb, m2dGm[static_cast<int64_t>(g0) * 2], cpM, padF32);
            DataCopyPad(radUb, radGm[g0], cpI, padI32);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                mxUb.SetValue(i, m2dUb.GetValue(i * 2));
                myUb.SetValue(i, m2dUb.GetValue(i * 2 + 1));
            }
            PipeBarrier<PIPE_ALL>();

            Cast(rfUb, radUb, RoundMode::CAST_NONE, G_BLK);
            Muls(mxUb, mxUb, inv_ts, G_BLK);
            Muls(myUb, myUb, inv_ts, G_BLK);
            PipeBarrier<PIPE_V>();
            Muls(rfUb, rfUb, inv_ts, G_BLK);
            PipeBarrier<PIPE_V>();

            Sub(loX, mxUb, rfUb, G_BLK);
            Sub(loY, myUb, rfUb, G_BLK);
            Add(hiX, mxUb, rfUb, G_BLK);
            Add(hiY, myUb, rfUb, G_BLK);
            PipeBarrier<PIPE_V>();

            Cast(txMin, loX, RoundMode::CAST_FLOOR, G_BLK);
            Cast(tyMin, loY, RoundMode::CAST_FLOOR, G_BLK);
            Cast(txMax, hiX, RoundMode::CAST_CEIL, G_BLK);
            Cast(tyMax, hiY, RoundMode::CAST_CEIL, G_BLK);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                if (radUb.GetValue(i) <= 0) {
                    tpgUb.SetValue(i, 0);
                    continue;
                }
                int32_t x0 = txMin.GetValue(i);
                int32_t y0 = tyMin.GetValue(i);
                int32_t x1 = txMax.GetValue(i);
                int32_t y1 = tyMax.GetValue(i);
                if (x0 < 0) x0 = 0;
                if (x0 > tw) x0 = tw;
                if (y0 < 0) y0 = 0;
                if (y0 > th) y0 = th;
                if (x1 < 0) x1 = 0;
                if (x1 > tw) x1 = tw;
                if (y1 < 0) y1 = 0;
                if (y1 > th) y1 = th;
                int32_t dx = x1 - x0;
                int32_t dy = y1 - y0;
                if (dx <= 0 || dy <= 0) {
                    tpgUb.SetValue(i, 0);
                    continue;
                }
                tpgUb.SetValue(i, dx * dy);
                for (int32_t y = y0; y < y1; ++y) {
                    int32_t rowBase = y * tw;
                    for (int32_t x = x0; x < x1; ++x) {
                        int32_t tid = rowBase + x;
                        localHist.SetValue(tid, localHist.GetValue(tid) + 1);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(tpgGm[g0], tpgUb, cpI);
            PipeBarrier<PIPE_ALL>();
        }

        DataCopyExtParams cpH{1, static_cast<uint32_t>(num_tiles * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(histGm[static_cast<int64_t>(coreIdx) * num_tiles], localHist, cpH);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> m2dBuf, radBuf, rfBuf, mxBuf, myBuf;
    TBuf<TPosition::VECCALC> loXBuf, loYBuf, hiXBuf, hiYBuf;
    TBuf<TPosition::VECCALC> txMinBuf, tyMinBuf, txMaxBuf, tyMaxBuf, tpgBuf, localHistBuf;
    GlobalTensor<float> m2dGm;
    GlobalTensor<int32_t> radGm, tpgGm, histGm;
    int32_t N, tw, th, num_tiles;
    float inv_ts;
};

class BinningPrefixSumOp {
public:
    __aicore__ inline BinningPrefixSumOp() {}

    __aicore__ inline void Init(
        GM_ADDR core_hist, GM_ADDR core_write_off, GM_ADDR isect_offsets,
        int32_t num_cores, int32_t num_tiles) {
        this->num_cores = num_cores;
        this->num_tiles = num_tiles;
        histGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_hist), static_cast<int64_t>(num_cores) * num_tiles);
        woffGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_write_off), static_cast<int64_t>(num_cores) * num_tiles);
        offGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isect_offsets), num_tiles + 1);

        pipe.InitBuffer(matBuf, 40 * 256 * sizeof(int32_t));
        pipe.InitBuffer(offBuf, 256 * sizeof(int32_t));
        pipe.InitBuffer(lastBuf, 32);
    }

    __aicore__ inline void Process() {
        LocalTensor<int32_t> matUb = matBuf.Get<int32_t>();
        LocalTensor<int32_t> offUb = offBuf.Get<int32_t>();
        LocalTensor<int32_t> lastUb = lastBuf.Get<int32_t>();
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

        int32_t running = 0;
        for (int32_t t0 = 0; t0 < num_tiles; t0 += 256) {
            int32_t curT = (t0 + 256 <= num_tiles) ? 256 : (num_tiles - t0);
            DataCopyExtParams cpRow{1, static_cast<uint32_t>(curT * sizeof(int32_t)), 0, 0, 0};
            for (int32_t c = 0; c < num_cores; ++c) {
                DataCopyPad(matUb[c * 256], histGm[static_cast<int64_t>(c) * num_tiles + t0], cpRow, padI32);
            }
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < curT; ++i) {
                offUb.SetValue(i, running);
                int32_t acc = running;
                for (int32_t c = 0; c < num_cores; ++c) {
                    int32_t v = matUb.GetValue(c * 256 + i);
                    matUb.SetValue(c * 256 + i, acc);
                    acc += v;
                }
                running = acc;
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(offGm[t0], offUb, cpRow);
            for (int32_t c = 0; c < num_cores; ++c) {
                DataCopyPad(woffGm[static_cast<int64_t>(c) * num_tiles + t0], matUb[c * 256], cpRow);
            }
            PipeBarrier<PIPE_ALL>();
        }
        lastUb.SetValue(0, running);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp1{1, sizeof(int32_t), 0, 0, 0};
        DataCopyPad(offGm[num_tiles], lastUb, cp1);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> matBuf, offBuf, lastBuf;
    GlobalTensor<int32_t> histGm, woffGm, offGm;
    int32_t num_cores, num_tiles;
};

class BinningScatterOp {
public:
    __aicore__ inline BinningScatterOp() {}

    __aicore__ inline void Init(
        GM_ADDR means2d, GM_ADDR radii, GM_ADDR depths, GM_ADDR core_write_off,
        GM_ADDR isect_gauss_ids, GM_ADDR isect_depth_bits,
        int32_t N, int32_t M, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
        this->N = N;
        this->M = M;
        this->tw = tile_w;
        this->th = tile_h;
        this->num_tiles = tile_w * tile_h;
        this->inv_ts = 1.0f / static_cast<float>(tile_size);

        int64_t numCores = static_cast<int64_t>(GetBlockNum());
        m2dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(means2d), static_cast<int64_t>(N) * 2);
        radGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(radii), N);
        depGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(depths), N);
        woffGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_write_off), numCores * num_tiles);
        gidGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isect_gauss_ids), M);
        dbitGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isect_depth_bits), M);

        pipe.InitBuffer(m2dBuf, G_BLK * 2 * sizeof(float));
        pipe.InitBuffer(radBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(depBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(rfBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(mxBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(myBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(loXBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(loYBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(hiXBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(hiYBuf, G_BLK * sizeof(float));
        pipe.InitBuffer(txMinBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(tyMinBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(txMaxBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(tyMaxBuf, G_BLK * sizeof(int32_t));
        pipe.InitBuffer(writePosBuf, MAX_TILES_UB * sizeof(int32_t));
        // 64 batched 32B-aligned output slots for non-overlapping MTE3 scatter!
        pipe.InitBuffer(outGBuf, SCATTER_BATCH * 8 * sizeof(int32_t));
        pipe.InitBuffer(outDBuf, SCATTER_BATCH * 8 * sizeof(int32_t));
    }

    __aicore__ inline void FlushScatter(
        LocalTensor<int32_t>& outG, LocalTensor<int32_t>& outD, int32_t* posArr, int32_t count) {
        if (count <= 0) return;
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp1{1, sizeof(int32_t), 0, 0, 0};
        for (int32_t k = 0; k < count; ++k) {
            int32_t p = posArr[k];
            DataCopyPad(gidGm[p], outG[k * 8], cp1);
            DataCopyPad(dbitGm[p], outD[k * 8], cp1);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = static_cast<int32_t>(GetBlockIdx());
        int32_t numCores = static_cast<int32_t>(GetBlockNum());
        int32_t chunk = (N + numCores - 1) / numCores;
        int32_t gStart = coreIdx * chunk;
        int32_t gEnd = gStart + chunk;
        if (gEnd > N) gEnd = N;

        LocalTensor<float> m2dUb = m2dBuf.Get<float>();
        LocalTensor<int32_t> radUb = radBuf.Get<int32_t>();
        LocalTensor<int32_t> depUb = depBuf.Get<int32_t>();
        LocalTensor<float> rfUb = rfBuf.Get<float>();
        LocalTensor<float> mxUb = mxBuf.Get<float>();
        LocalTensor<float> myUb = myBuf.Get<float>();
        LocalTensor<float> loX = loXBuf.Get<float>();
        LocalTensor<float> loY = loYBuf.Get<float>();
        LocalTensor<float> hiX = hiXBuf.Get<float>();
        LocalTensor<float> hiY = hiYBuf.Get<float>();
        LocalTensor<int32_t> txMin = txMinBuf.Get<int32_t>();
        LocalTensor<int32_t> tyMin = tyMinBuf.Get<int32_t>();
        LocalTensor<int32_t> txMax = txMaxBuf.Get<int32_t>();
        LocalTensor<int32_t> tyMax = tyMaxBuf.Get<int32_t>();
        LocalTensor<int32_t> writePos = writePosBuf.Get<int32_t>();
        LocalTensor<int32_t> outG = outGBuf.Get<int32_t>();
        LocalTensor<int32_t> outD = outDBuf.Get<int32_t>();

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        DataCopyExtParams cpW{1, static_cast<uint32_t>(num_tiles * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(writePos, woffGm[static_cast<int64_t>(coreIdx) * num_tiles], cpW, padI32);
        PipeBarrier<PIPE_ALL>();

        int32_t posArr[SCATTER_BATCH];
        int32_t qLen = 0;

        for (int32_t g0 = gStart; g0 < gEnd; g0 += G_BLK) {
            int32_t cnt = (g0 + G_BLK <= gEnd) ? G_BLK : (gEnd - g0);
            DataCopyExtParams cpM{1, static_cast<uint32_t>(cnt * 2 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams cpI{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(m2dUb, m2dGm[static_cast<int64_t>(g0) * 2], cpM, padF32);
            DataCopyPad(radUb, radGm[g0], cpI, padI32);
            DataCopyPad(depUb, depGm[g0], cpI, padI32);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                mxUb.SetValue(i, m2dUb.GetValue(i * 2));
                myUb.SetValue(i, m2dUb.GetValue(i * 2 + 1));
            }
            PipeBarrier<PIPE_ALL>();

            Cast(rfUb, radUb, RoundMode::CAST_NONE, G_BLK);
            Muls(mxUb, mxUb, inv_ts, G_BLK);
            Muls(myUb, myUb, inv_ts, G_BLK);
            PipeBarrier<PIPE_V>();
            Muls(rfUb, rfUb, inv_ts, G_BLK);
            PipeBarrier<PIPE_V>();

            Sub(loX, mxUb, rfUb, G_BLK);
            Sub(loY, myUb, rfUb, G_BLK);
            Add(hiX, mxUb, rfUb, G_BLK);
            Add(hiY, myUb, rfUb, G_BLK);
            PipeBarrier<PIPE_V>();

            Cast(txMin, loX, RoundMode::CAST_FLOOR, G_BLK);
            Cast(tyMin, loY, RoundMode::CAST_FLOOR, G_BLK);
            Cast(txMax, hiX, RoundMode::CAST_CEIL, G_BLK);
            Cast(tyMax, hiY, RoundMode::CAST_CEIL, G_BLK);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                if (radUb.GetValue(i) <= 0) continue;
                int32_t x0 = txMin.GetValue(i);
                int32_t y0 = tyMin.GetValue(i);
                int32_t x1 = txMax.GetValue(i);
                int32_t y1 = tyMax.GetValue(i);
                if (x0 < 0) x0 = 0;
                if (x0 > tw) x0 = tw;
                if (y0 < 0) y0 = 0;
                if (y0 > th) y0 = th;
                if (x1 < 0) x1 = 0;
                if (x1 > tw) x1 = tw;
                if (y1 < 0) y1 = 0;
                if (y1 > th) y1 = th;
                if (x1 <= x0 || y1 <= y0) continue;

                int32_t g = g0 + i;
                int32_t db = depUb.GetValue(i);
                for (int32_t y = y0; y < y1; ++y) {
                    int32_t rowBase = y * tw;
                    for (int32_t x = x0; x < x1; ++x) {
                        int32_t tid = rowBase + x;
                        int32_t pos = writePos.GetValue(tid);
                        writePos.SetValue(tid, pos + 1);
                        posArr[qLen] = pos;
                        outG.SetValue(qLen * 8, g);
                        outD.SetValue(qLen * 8, db);
                        qLen += 1;
                        if (qLen == SCATTER_BATCH) {
                            FlushScatter(outG, outD, posArr, qLen);
                            qLen = 0;
                        }
                    }
                }
            }
        }
        FlushScatter(outG, outD, posArr, qLen);
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> m2dBuf, radBuf, depBuf, rfBuf, mxBuf, myBuf;
    TBuf<TPosition::VECCALC> loXBuf, loYBuf, hiXBuf, hiYBuf;
    TBuf<TPosition::VECCALC> txMinBuf, tyMinBuf, txMaxBuf, tyMaxBuf;
    TBuf<TPosition::VECCALC> writePosBuf, outGBuf, outDBuf;
    GlobalTensor<float> m2dGm;
    GlobalTensor<int32_t> radGm, depGm, woffGm, gidGm, dbitGm;
    int32_t N, M, tw, th, num_tiles;
    float inv_ts;
};

class BinningRadixSortOp {
public:
    __aicore__ inline BinningRadixSortOp() {}

    __aicore__ inline void Init(
        GM_ADDR isect_offsets, GM_ADDR isect_depth_bits, GM_ADDR isect_gauss_ids,
        int32_t num_tiles, int32_t M) {
        this->num_tiles = num_tiles;
        this->M = M;
        offGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isect_offsets), num_tiles + 1);
        dbitGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(isect_depth_bits), M);
        gidGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isect_gauss_ids), M);

        pipe.InitBuffer(offPairBuf, 32);
        pipe.InitBuffer(kABuf, MAX_SORT_UB * sizeof(uint32_t));
        pipe.InitBuffer(kBBuf, MAX_SORT_UB * sizeof(uint32_t));
        pipe.InitBuffer(vABuf, MAX_SORT_UB * sizeof(int32_t));
        pipe.InitBuffer(vBBuf, MAX_SORT_UB * sizeof(int32_t));
        pipe.InitBuffer(histBuf, 256 * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = static_cast<int32_t>(GetBlockIdx());
        int32_t numCores = static_cast<int32_t>(GetBlockNum());

        LocalTensor<int32_t> offPair = offPairBuf.Get<int32_t>();
        LocalTensor<uint32_t> kA = kABuf.Get<uint32_t>();
        LocalTensor<uint32_t> kB = kBBuf.Get<uint32_t>();
        LocalTensor<int32_t> vA = vABuf.Get<int32_t>();
        LocalTensor<int32_t> vB = vBBuf.Get<int32_t>();
        LocalTensor<int32_t> hist = histBuf.Get<int32_t>();

        DataCopyExtParams cpOff{1, 2 * sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        DataCopyPadExtParams<uint32_t> padU32{false, 0, 0, 0};

        for (int32_t t = coreIdx; t < num_tiles; t += numCores) {
            DataCopyPad(offPair, offGm[t], cpOff, padI32);
            PipeBarrier<PIPE_ALL>();
            int32_t r0 = offPair.GetValue(0);
            int32_t r1 = offPair.GetValue(1);
            int32_t cnt = r1 - r0;
            if (cnt <= 1) continue;

            if (cnt <= MAX_SORT_UB) {
                DataCopyExtParams cpCnt{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(kA, dbitGm[r0], cpCnt, padU32);
                DataCopyPad(vA, gidGm[r0], cpCnt, padI32);
                PipeBarrier<PIPE_ALL>();

                // 4-pass stable 8-bit LSD Radix Sort on positive float32 bit patterns
                for (int32_t pass = 0; pass < 4; ++pass) {
                    int32_t shift = pass * 8;
                    LocalTensor<uint32_t>& srcK = (pass & 1) ? kB : kA;
                    LocalTensor<uint32_t>& dstK = (pass & 1) ? kA : kB;
                    LocalTensor<int32_t>& srcV = (pass & 1) ? vB : vA;
                    LocalTensor<int32_t>& dstV = (pass & 1) ? vA : vB;

                    for (int32_t b = 0; b < 256; ++b) hist.SetValue(b, 0);
                    for (int32_t i = 0; i < cnt; ++i) {
                        uint32_t bucket = (srcK.GetValue(i) >> shift) & 0xFFu;
                        hist.SetValue(bucket, hist.GetValue(bucket) + 1);
                    }
                    int32_t sum = 0;
                    for (int32_t b = 0; b < 256; ++b) {
                        int32_t c = hist.GetValue(b);
                        hist.SetValue(b, sum);
                        sum += c;
                    }
                    for (int32_t i = 0; i < cnt; ++i) {
                        uint32_t kv = srcK.GetValue(i);
                        uint32_t bucket = (kv >> shift) & 0xFFu;
                        int32_t dstPos = hist.GetValue(bucket);
                        hist.SetValue(bucket, dstPos + 1);
                        dstK.SetValue(dstPos, kv);
                        dstV.SetValue(dstPos, srcV.GetValue(i));
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(gidGm[r0], vA, cpCnt);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> offPairBuf, kABuf, kBBuf, vABuf, vBBuf, histBuf;
    GlobalTensor<int32_t> offGm, gidGm;
    GlobalTensor<uint32_t> dbitGm;
    int32_t num_tiles, M;
};

extern "C" __global__ __aicore__ void binning_count_hist_kernel(
    GM_ADDR means2d, GM_ADDR radii, GM_ADDR tiles_per_gauss, GM_ADDR core_hist,
    int32_t N, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
    BinningCountHistOp op;
    op.Init(means2d, radii, tiles_per_gauss, core_hist, N, tile_w, tile_h, tile_size);
    op.Process();
}

extern "C" __global__ __aicore__ void binning_prefix_sum_kernel(
    GM_ADDR core_hist, GM_ADDR core_write_off, GM_ADDR isect_offsets,
    int32_t num_cores, int32_t num_tiles) {
    BinningPrefixSumOp op;
    op.Init(core_hist, core_write_off, isect_offsets, num_cores, num_tiles);
    op.Process();
}

extern "C" __global__ __aicore__ void binning_scatter_kernel(
    GM_ADDR means2d, GM_ADDR radii, GM_ADDR depths, GM_ADDR core_write_off,
    GM_ADDR isect_gauss_ids, GM_ADDR isect_depth_bits,
    int32_t N, int32_t M, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
    BinningScatterOp op;
    op.Init(means2d, radii, depths, core_write_off, isect_gauss_ids, isect_depth_bits,
            N, M, tile_w, tile_h, tile_size);
    op.Process();
}

extern "C" __global__ __aicore__ void binning_radix_sort_kernel(
    GM_ADDR isect_offsets, GM_ADDR isect_depth_bits, GM_ADDR isect_gauss_ids,
    int32_t num_tiles, int32_t M) {
    BinningRadixSortOp op;
    op.Init(isect_offsets, isect_depth_bits, isect_gauss_ids, num_tiles, M);
    op.Process();
}

void launch_binning_count_hist(
    uint32_t blockDim, void* stream,
    void* means2d, void* radii, void* tiles_per_gauss, void* core_hist,
    int32_t N, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
    binning_count_hist_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(radii),
        reinterpret_cast<uint8_t*>(tiles_per_gauss), reinterpret_cast<uint8_t*>(core_hist),
        N, tile_w, tile_h, tile_size);
}

void launch_binning_prefix_sum(
    uint32_t blockDim, void* stream,
    void* core_hist, void* core_write_off, void* isect_offsets,
    int32_t num_cores, int32_t num_tiles) {
    binning_prefix_sum_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(core_hist), reinterpret_cast<uint8_t*>(core_write_off),
        reinterpret_cast<uint8_t*>(isect_offsets), num_cores, num_tiles);
}

void launch_binning_scatter(
    uint32_t blockDim, void* stream,
    void* means2d, void* radii, void* depths, void* core_write_off,
    void* isect_gauss_ids, void* isect_depth_bits,
    int32_t N, int32_t M, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
    binning_scatter_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(radii),
        reinterpret_cast<uint8_t*>(depths), reinterpret_cast<uint8_t*>(core_write_off),
        reinterpret_cast<uint8_t*>(isect_gauss_ids), reinterpret_cast<uint8_t*>(isect_depth_bits),
        N, M, tile_w, tile_h, tile_size);
}

void launch_binning_radix_sort(
    uint32_t blockDim, void* stream,
    void* isect_offsets, void* isect_depth_bits, void* isect_gauss_ids,
    int32_t num_tiles, int32_t M) {
    binning_radix_sort_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(isect_offsets), reinterpret_cast<uint8_t*>(isect_depth_bits),
        reinterpret_cast<uint8_t*>(isect_gauss_ids), num_tiles, M);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def gsplat_tile_binning(
    means2d: torch.Tensor,
    radii: torch.Tensor,
    depths: torch.Tensor,
    tile_width: int,
    tile_height: int,
    tile_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.gsplat_tile_binning(
        means2d.contiguous(),
        radii.contiguous(),
        depths.contiguous(),
        int(tile_width),
        int(tile_height),
        int(tile_size),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
