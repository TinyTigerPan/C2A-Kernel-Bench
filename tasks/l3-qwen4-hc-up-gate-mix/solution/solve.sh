#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr int32_t C_TILE = 64;
constexpr int32_t MAX_R = 320;
constexpr int32_t HC = 4;

class HcUpGateMixBaseline {
public:
    __aicore__ inline HcUpGateMixBaseline() {}

    __aicore__ inline void Init(
        GM_ADDR out_gm, GM_ADDR lowrank_gm, GM_ADDR xn_gm, GM_ADDR w_up_gm,
        int32_t M, int32_t H, int32_t R,
        int64_t stride_out, int64_t stride_lr, int64_t stride_xn, uint32_t block_num) {
        this->M = M;
        this->H = H;
        this->R = R;
        this->stride_out = stride_out;
        this->stride_lr = stride_lr;
        this->stride_xn = stride_xn;
        this->num_c_tiles = H / C_TILE;
        int64_t total_tiles = static_cast<int64_t>(M) * num_c_tiles;
        int64_t core_id = GetBlockIdx();
        int64_t base = total_tiles / block_num;
        int64_t rem = total_tiles % block_num;
        this->start_tile = core_id * base + (core_id < rem ? core_id : rem);
        this->core_tiles = base + (core_id < rem ? 1 : 0);

        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm), static_cast<int64_t>(M) * stride_out);
        lrGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(lowrank_gm), static_cast<int64_t>(M) * stride_lr);
        xnGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xn_gm), static_cast<int64_t>(M) * stride_xn);
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_up_gm), static_cast<int64_t>(HC) * H * R);

        pipe.InitBuffer(lrInQ, 1, MAX_R * sizeof(bfloat16_t));
        pipe.InitBuffer(xnInQ, 1, C_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(wInQ, 1, C_TILE * MAX_R * sizeof(bfloat16_t));
        pipe.InitBuffer(outQ, 1, C_TILE * sizeof(bfloat16_t));

        pipe.InitBuffer(lrF32Buf, MAX_R * sizeof(float));
        pipe.InitBuffer(xnF32Buf, C_TILE * sizeof(float));
        pipe.InitBuffer(wRowF32Buf, MAX_R * sizeof(float));
        pipe.InitBuffer(prodBuf, MAX_R * sizeof(float));
        pipe.InitBuffer(redWorkBuf, 64 * sizeof(float));
        pipe.InitBuffer(gateBuf, C_TILE * sizeof(float));
        pipe.InitBuffer(onesBuf, C_TILE * sizeof(float));
        pipe.InitBuffer(accBuf, C_TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (core_tiles <= 0) return;
        LocalTensor<float> lrF32 = lrF32Buf.Get<float>();
        LocalTensor<float> xnF32 = xnF32Buf.Get<float>();
        LocalTensor<float> wRowF32 = wRowF32Buf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> redWork = redWorkBuf.Get<float>();
        LocalTensor<float> gate = gateBuf.Get<float>();
        LocalTensor<float> ones = onesBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        Duplicate(ones, 1.0f, C_TILE);

        int32_t cached_m = -1;
        for (int64_t ti = 0; ti < core_tiles; ++ti) {
            int64_t tile_idx = start_tile + ti;
            int32_t m = static_cast<int32_t>(tile_idx / num_c_tiles);
            int32_t ct = static_cast<int32_t>(tile_idx % num_c_tiles);
            int32_t c_off = ct * C_TILE;

            if (m != cached_m) {
                LocalTensor<bfloat16_t> lrIn = lrInQ.AllocTensor<bfloat16_t>();
                int64_t lr_off = static_cast<int64_t>(m) * stride_lr;
                if ((lr_off & 15) == 0) {
                    DataCopy(lrIn, lrGm[lr_off], R);
                } else {
                    DataCopyExtParams cp{1, static_cast<uint32_t>(R * sizeof(bfloat16_t)), 0, 0, 0};
                    DataCopyPadExtParams<bfloat16_t> pp{false, 0, 0, static_cast<bfloat16_t>(0)};
                    DataCopyPad(lrIn, lrGm[lr_off], cp, pp);
                }
                lrInQ.EnQue(lrIn);
                lrIn = lrInQ.DeQue<bfloat16_t>();
                Cast(lrF32, lrIn, RoundMode::CAST_NONE, R);
                lrInQ.FreeTensor(lrIn);
                cached_m = m;
            }

            Duplicate(acc, 0.0f, C_TILE);
            for (int32_t s = 0; s < HC; ++s) {
                int64_t w_row_base = static_cast<int64_t>(s) * H + c_off;
                LocalTensor<bfloat16_t> wIn = wInQ.AllocTensor<bfloat16_t>();
                DataCopy(wIn, wGm[w_row_base * R], C_TILE * R);
                wInQ.EnQue(wIn);
                wIn = wInQ.DeQue<bfloat16_t>();

                for (int32_t j = 0; j < C_TILE; ++j) {
                    Cast(wRowF32, wIn[j * R], RoundMode::CAST_NONE, R);
                    Mul(prod, lrF32, wRowF32, R);
                    ReduceSum(redWork, prod, prod, R);
                    PipeBarrier<PIPE_ALL>();
                    gate.SetValue(j, redWork.GetValue(0));
                }
                wInQ.FreeTensor(wIn);
                PipeBarrier<PIPE_ALL>();

                Muls(gate, gate, -1.0f, C_TILE);
                Mins(gate, gate, 80.0f, C_TILE);
                Maxs(gate, gate, -80.0f, C_TILE);
                Exp(gate, gate, C_TILE);
                Adds(gate, gate, 1.0f, C_TILE);
                Div(gate, ones, gate, C_TILE);

                LocalTensor<bfloat16_t> xnIn = xnInQ.AllocTensor<bfloat16_t>();
                int64_t xn_off = static_cast<int64_t>(m) * stride_xn + s * H + c_off;
                if ((xn_off & 15) == 0) {
                    DataCopy(xnIn, xnGm[xn_off], C_TILE);
                } else {
                    DataCopyExtParams cp{1, static_cast<uint32_t>(C_TILE * sizeof(bfloat16_t)), 0, 0, 0};
                    DataCopyPadExtParams<bfloat16_t> pp{false, 0, 0, static_cast<bfloat16_t>(0)};
                    DataCopyPad(xnIn, xnGm[xn_off], cp, pp);
                }
                xnInQ.EnQue(xnIn);
                xnIn = xnInQ.DeQue<bfloat16_t>();
                Cast(xnF32, xnIn, RoundMode::CAST_NONE, C_TILE);
                xnInQ.FreeTensor(xnIn);

                Mul(gate, gate, xnF32, C_TILE);
                Add(acc, acc, gate, C_TILE);
            }

            Muls(acc, acc, 0.25f, C_TILE);
            LocalTensor<bfloat16_t> outL = outQ.AllocTensor<bfloat16_t>();
            Cast(outL, acc, RoundMode::CAST_RINT, C_TILE);
            outQ.EnQue(outL);
            outL = outQ.DeQue<bfloat16_t>();
            int64_t out_off = static_cast<int64_t>(m) * stride_out + c_off;
            if ((out_off & 15) == 0) {
                DataCopy(outGm[out_off], outL, C_TILE);
            } else {
                DataCopyExtParams cp{1, static_cast<uint32_t>(C_TILE * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(outGm[out_off], outL, cp);
            }
            outQ.FreeTensor(outL);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> lrInQ, xnInQ, wInQ;
    TQue<QuePosition::VECOUT, 1> outQ;
    TBuf<TPosition::VECCALC> lrF32Buf, xnF32Buf, wRowF32Buf, prodBuf, redWorkBuf, gateBuf, onesBuf, accBuf;
    GlobalTensor<bfloat16_t> outGm, lrGm, xnGm, wGm;
    int32_t M = 0, H = 0, R = 0, num_c_tiles = 0;
    int64_t stride_out = 0, stride_lr = 0, stride_xn = 0, start_tile = 0, core_tiles = 0;
};
} // namespace

extern "C" __global__ __aicore__ void hc_up_gate_mix_kernel(
    GM_ADDR out_gm, GM_ADDR lowrank_gm, GM_ADDR xn_gm, GM_ADDR w_up_gm,
    int32_t M, int32_t H, int32_t R,
    int64_t stride_out, int64_t stride_lr, int64_t stride_xn, uint32_t block_num) {
    HcUpGateMixBaseline op;
    op.Init(out_gm, lowrank_gm, xn_gm, w_up_gm, M, H, R, stride_out, stride_lr, stride_xn, block_num);
    op.Process();
}

void launch_hc_up_gate_mix(
    void* stream, void* out_ptr, void* lowrank_ptr, void* xn_ptr, void* w_up_ptr,
    int32_t M, int32_t H, int32_t R,
    int64_t stride_out, int64_t stride_lr, int64_t stride_xn, uint32_t block_num) {
    hc_up_gate_mix_kernel<<<block_num, nullptr, stream>>>(
        out_ptr, lowrank_ptr, xn_ptr, w_up_ptr, M, H, R, stride_out, stride_lr, stride_xn, block_num);
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>

void launch_hc_up_gate_mix(
    void* stream, void* out_ptr, void* lowrank_ptr, void* xn_ptr, void* w_up_ptr,
    int32_t M, int32_t H, int32_t R,
    int64_t stride_out, int64_t stride_lr, int64_t stride_xn, uint32_t block_num);

void qwen4_exp_hc_up_gate_mix(at::Tensor out, at::Tensor lowrank,
                              at::Tensor xn, at::Tensor w_up) {
    int32_t M = static_cast<int32_t>(lowrank.size(0));
    int32_t R = static_cast<int32_t>(lowrank.size(1));
    int32_t H = static_cast<int32_t>(out.size(1));
    TORCH_CHECK((H == 2560 && R == 320) || (H == 2048 && R == 256), "Unsupported (H, R)");
    if (M == 0) return;

    void* o_ptr = out.data_ptr();
    void* l_ptr = lowrank.data_ptr();
    void* x_ptr = xn.data_ptr();
    void* w_ptr = w_up.data_ptr();
    int64_t s_out = out.stride(0);
    int64_t s_lr = lowrank.stride(0);
    int64_t s_xn = xn.stride(0);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_qwen4_hc_up_gate_mix");
    cmd.SetCustomHandler([stream, o_ptr, l_ptr, x_ptr, w_ptr, M, H, R, s_out, s_lr, s_xn]() -> int {
        int64_t aiv_num = 40;
        aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
        uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
        launch_hc_up_gate_mix(stream, o_ptr, l_ptr, x_ptr, w_ptr, M, H, R, s_out, s_lr, s_xn, block_num);
        return 0;
    });
    cmd.Run();
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("qwen4_exp_hc_up_gate_mix", &qwen4_exp_hc_up_gate_mix, "Ascend C Qwen4 HC Up Gate Mix");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def qwen4_exp_hc_up_gate_mix(
    out: torch.Tensor,
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
) -> None:
    c2a_ext.qwen4_exp_hc_up_gate_mix(out, lowrank, xn, w_up)
SOL_EOF

bash /workspace/build.sh
