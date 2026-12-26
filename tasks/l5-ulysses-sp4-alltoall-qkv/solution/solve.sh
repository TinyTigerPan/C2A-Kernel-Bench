#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'PACK_EOF' > csrc/pack_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t PACK_TILE = 4096;

class UlyssesPackOracle {
public:
    __aicore__ inline void Init(GM_ADDR x_in, GM_ADDR send_out,
                                int64_t BS, int64_t W, int64_t chunk_elems) {
        this->BS = BS;
        this->W = W;
        this->chunk_elems = chunk_elems;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_in, BS * W * chunk_elems);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)send_out, W * BS * chunk_elems);
        pipe.InitBuffer(copyBuf, PACK_TILE * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalChunks = BS * W;
        LocalTensor<bfloat16_t> ub = copyBuf.Get<bfloat16_t>();

        for (int64_t idx = cid; idx < totalChunks; idx += cnum) {
            int64_t bs = idx / W;
            int64_t w = idx % W;
            int64_t srcBase = (bs * W + w) * chunk_elems;
            int64_t dstBase = (w * BS + bs) * chunk_elems;
            for (int64_t off = 0; off < chunk_elems; off += PACK_TILE) {
                int32_t cur = static_cast<int32_t>(chunk_elems - off);
                if (cur > PACK_TILE) cur = PACK_TILE;
                DataCopy(ub, xGm[srcBase + off], cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[dstBase + off], ub, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> copyBuf;
    GlobalTensor<bfloat16_t> xGm, outGm;
    int64_t BS, W, chunk_elems;
};

extern "C" __global__ __aicore__ void ulysses_pack_kernel(
    GM_ADDR x_in, GM_ADDR send_out,
    int64_t BS, int64_t W, int64_t chunk_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    UlyssesPackOracle op;
    op.Init(x_in, send_out, BS, W, chunk_elems);
    op.Process();
}

void launch_ulysses_pack(uint32_t blockDim, void* stream,
                         void* x_in, void* send_out,
                         int64_t BS, int64_t W, int64_t chunk_elems) {
    ulysses_pack_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_in), reinterpret_cast<uint8_t*>(send_out),
        BS, W, chunk_elems);
}
PACK_EOF

cat << 'UNPACK_EOF' > csrc/unpack_rope_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t H_TILE = 8;
constexpr int32_t MAX_D = 256;

class UlyssesUnpackRopeOracle {
public:
    __aicore__ inline void Init(GM_ADDR recv_in, GM_ADDR cos_in, GM_ADDR sin_in, GM_ADDR y_out,
                                int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D) {
        this->W = W;
        this->B = B;
        this->S_loc = S_loc;
        this->H_loc = H_loc;
        this->D = D;
        this->halfD = D / 2;
        int64_t totalElems = W * B * S_loc * H_loc * D;
        recvGm.SetGlobalBuffer((__gm__ bfloat16_t*)recv_in, totalElems);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t*)y_out, totalElems);
        cosGm.SetGlobalBuffer((__gm__ float*)cos_in, W * S_loc * halfD);
        sinGm.SetGlobalBuffer((__gm__ float*)sin_in, W * S_loc * halfD);

        pipe.InitBuffer(inBuf, H_TILE * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(outBuf, H_TILE * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(cosBuf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(sinBuf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(x0Buf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(x1Buf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(t0Buf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(t1Buf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(y0Buf, (MAX_D / 2) * sizeof(float));
        pipe.InitBuffer(y1Buf, (MAX_D / 2) * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t S_full = W * S_loc;
        int64_t totalToks = B * S_full;

        LocalTensor<bfloat16_t> inUb = inBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> outUb = outBuf.Get<bfloat16_t>();
        LocalTensor<float> cosUb = cosBuf.Get<float>();
        LocalTensor<float> sinUb = sinBuf.Get<float>();
        LocalTensor<float> x0 = x0Buf.Get<float>();
        LocalTensor<float> x1 = x1Buf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> y0 = y0Buf.Get<float>();
        LocalTensor<float> y1 = y1Buf.Get<float>();

        int32_t hd = static_cast<int32_t>(halfD);
        int32_t dInt = static_cast<int32_t>(D);

        for (int64_t tok = cid; tok < totalToks; tok += cnum) {
            int64_t b = tok / S_full;
            int64_t s_full = tok % S_full;
            int64_t src_r = s_full / S_loc;
            int64_t s_loc = s_full % S_loc;

            DataCopy(cosUb, cosGm[s_full * halfD], hd);
            DataCopy(sinUb, sinGm[s_full * halfD], hd);
            PipeBarrier<PIPE_ALL>();

            int64_t recvBase = (((src_r * B + b) * S_loc + s_loc) * H_loc) * D;
            int64_t outBase = ((b * S_full + s_full) * H_loc) * D;

            for (int64_t h0 = 0; h0 < H_loc; h0 += H_TILE) {
                int64_t hCur = H_loc - h0;
                if (hCur > H_TILE) hCur = H_TILE;
                int32_t copyElems = static_cast<int32_t>(hCur * D);

                DataCopy(inUb, recvGm[recvBase + h0 * D], copyElems);
                PipeBarrier<PIPE_ALL>();

                for (int32_t h = 0; h < hCur; ++h) {
                    int32_t off0 = h * dInt;
                    int32_t off1 = off0 + hd;
                    Cast(x0, inUb[off0], RoundMode::CAST_NONE, hd);
                    Cast(x1, inUb[off1], RoundMode::CAST_NONE, hd);
                    PipeBarrier<PIPE_V>();

                    Mul(t0, x0, cosUb, hd);
                    Mul(t1, x1, sinUb, hd);
                    PipeBarrier<PIPE_V>();
                    Sub(y0, t0, t1, hd);

                    Mul(t0, x0, sinUb, hd);
                    Mul(t1, x1, cosUb, hd);
                    PipeBarrier<PIPE_V>();
                    Add(y1, t0, t1, hd);
                    PipeBarrier<PIPE_V>();

                    Cast(outUb[off0], y0, RoundMode::CAST_RINT, hd);
                    Cast(outUb[off1], y1, RoundMode::CAST_RINT, hd);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[outBase + h0 * D], outUb, copyElems);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf, cosBuf, sinBuf, x0Buf, x1Buf, t0Buf, t1Buf, y0Buf, y1Buf;
    GlobalTensor<bfloat16_t> recvGm, yGm;
    GlobalTensor<float> cosGm, sinGm;
    int64_t W, B, S_loc, H_loc, D, halfD;
};

extern "C" __global__ __aicore__ void ulysses_unpack_rope_kernel(
    GM_ADDR recv_in, GM_ADDR cos_in, GM_ADDR sin_in, GM_ADDR y_out,
    int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    UlyssesUnpackRopeOracle op;
    op.Init(recv_in, cos_in, sin_in, y_out, W, B, S_loc, H_loc, D);
    op.Process();
}

void launch_ulysses_unpack_rope(uint32_t blockDim, void* stream,
                                void* recv_in, void* cos_in, void* sin_in, void* y_out,
                                int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D) {
    ulysses_unpack_rope_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(recv_in), reinterpret_cast<uint8_t*>(cos_in),
        reinterpret_cast<uint8_t*>(sin_in), reinterpret_cast<uint8_t*>(y_out),
        W, B, S_loc, H_loc, D);
}
UNPACK_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

void launch_ulysses_pack(uint32_t blockDim, void* stream,
                         void* x_in, void* send_out,
                         int64_t BS, int64_t W, int64_t chunk_elems);
void launch_ulysses_unpack_rope(uint32_t blockDim, void* stream,
                                void* recv_in, void* cos_in, void* sin_in, void* y_out,
                                int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D);

torch::Tensor ulysses_pack_op(torch::Tensor x_local, int64_t world) {
    int64_t B = x_local.size(0);
    int64_t S = x_local.size(1);
    int64_t H = x_local.size(2);
    int64_t D = x_local.size(3);
    int64_t H_loc = H / world;
    auto send_buf = torch::empty({world, B, S, H_loc, D}, x_local.options());
    if (B == 0 || S == 0) return send_buf;
    int64_t BS = B * S;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(BS * world, 40));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_ulysses_pack(blockDim, stream,
                        x_local.data_ptr(), send_buf.data_ptr(),
                        BS, world, H_loc * D);
    return send_buf;
}

torch::Tensor ulysses_unpack_rope_op(torch::Tensor recv_buf, torch::Tensor cos, torch::Tensor sin) {
    int64_t W = recv_buf.size(0);
    int64_t B = recv_buf.size(1);
    int64_t S_loc = recv_buf.size(2);
    int64_t H_loc = recv_buf.size(3);
    int64_t D = recv_buf.size(4);
    auto y_out = torch::empty({B, W * S_loc, H_loc, D}, recv_buf.options());
    if (B == 0 || S_loc == 0) return y_out;
    int64_t totalToks = B * W * S_loc;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(totalToks, 40));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_ulysses_unpack_rope(blockDim, stream,
                               recv_buf.data_ptr(), cos.data_ptr(), sin.data_ptr(), y_out.data_ptr(),
                               W, B, S_loc, H_loc, D);
    return y_out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("ulysses_pack", &ulysses_pack_op, "Ascend C Ulysses Head-Shard Pack");
    m.def("ulysses_unpack_rope", &ulysses_unpack_rope_op, "Ascend C Ulysses Unpack + Split-Half RoPE");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def ulysses_sp4_alltoall_qkv(
    x_local: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group=None,
) -> torch.Tensor:
    world = dist.get_world_size(group)
    B, S_loc, H_tot, D = x_local.shape
    H_loc = H_tot // world
    if B == 0 or S_loc == 0:
        return torch.empty((B, world * S_loc, H_loc, D), dtype=x_local.dtype, device=x_local.device)
    send_buf = c2a_ext.ulysses_pack(x_local, world)
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)
    return c2a_ext.ulysses_unpack_rope(recv_buf, cos, sin)
SOL_EOF

bash build.sh
