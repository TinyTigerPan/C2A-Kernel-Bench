#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 512;

class MoeGatherPackOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR src_tok_idx, GM_ADDR send_buf, int64_t num_tokens, int64_t H) {
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        idxGm.SetGlobalBuffer((__gm__ int32_t*)src_tok_idx, num_tokens);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)send_buf, num_tokens * H);
        this->numTokens = num_tokens;
        this->H = H;
        pipe.InitBuffer(idxBuf, 16 * sizeof(int32_t));
        pipe.InitBuffer(dataBuf, TILE * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<int32_t> idxUb = idxBuf.Get<int32_t>();
        LocalTensor<bfloat16_t> tmp = dataBuf.Get<bfloat16_t>();
        DataCopyExtParams idxCp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> idxPp{false, 0, 0, 0};

        for (int64_t i = cid; i < numTokens; i += cnum) {
            DataCopyPad(idxUb, idxGm[i], idxCp, idxPp);
            PipeBarrier<PIPE_ALL>();
            int64_t srcRow = static_cast<int64_t>(idxUb.GetValue(0));
            for (int64_t off = 0; off < H; off += TILE) {
                int64_t cur = H - off;
                if (cur > TILE) cur = TILE;
                DataCopy(tmp, xGm[srcRow * H + off], cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[i * H + off], tmp, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> idxBuf, dataBuf;
    GlobalTensor<bfloat16_t> xGm, outGm;
    GlobalTensor<int32_t> idxGm;
    int64_t numTokens, H;
};

class MoeExpertSiluScaleOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR recv_buf, GM_ADDR local_expert_ids, GM_ADDR w_scale, GM_ADDR w_bias,
        GM_ADDR y_out, int64_t num_recv, int64_t H) {
        inGm.SetGlobalBuffer((__gm__ bfloat16_t*)recv_buf, num_recv * H);
        eidGm.SetGlobalBuffer((__gm__ int32_t*)local_expert_ids, num_recv);
        scaleGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_scale);
        biasGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_bias);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)y_out, num_recv * H);
        this->numRecv = num_recv;
        this->H = H;

        pipe.InitBuffer(eidBuf, 16 * sizeof(int32_t));
        pipe.InitBuffer(b0Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(b1Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(b2Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE * sizeof(float));
        pipe.InitBuffer(f2Buf, TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<int32_t> eidUb = eidBuf.Get<int32_t>();
        LocalTensor<bfloat16_t> b0 = b0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b1 = b1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b2 = b2Buf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f2 = f2Buf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        DataCopyExtParams idCp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> idPp{false, 0, 0, 0};

        for (int64_t i = cid; i < numRecv; i += cnum) {
            DataCopyPad(eidUb, eidGm[i], idCp, idPp);
            PipeBarrier<PIPE_ALL>();
            int64_t e = static_cast<int64_t>(eidUb.GetValue(0));
            for (int64_t off = 0; off < H; off += TILE) {
                int64_t cur = H - off;
                if (cur > TILE) cur = TILE;
                DataCopy(b0, inGm[i * H + off], cur);
                DataCopy(b1, scaleGm[e * H + off], cur);
                DataCopy(b2, biasGm[e * H + off], cur);
                PipeBarrier<PIPE_ALL>();

                Cast(f0, b0, RoundMode::CAST_NONE, cur);
                Cast(f1, b1, RoundMode::CAST_NONE, cur);
                Cast(f2, b2, RoundMode::CAST_NONE, cur);
                PipeBarrier<PIPE_V>();

                Mul(f0, f0, f1, cur);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f2, cur);
                PipeBarrier<PIPE_V>();

                Muls(tmp, f0, -1.0f, cur);
                PipeBarrier<PIPE_V>();
                Exp(tmp, tmp, cur);
                PipeBarrier<PIPE_V>();
                Adds(tmp, tmp, 1.0f, cur);
                PipeBarrier<PIPE_V>();
                Div(f0, f0, tmp, cur);
                PipeBarrier<PIPE_V>();

                Cast(b0, f0, RoundMode::CAST_RINT, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[i * H + off], b0, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> eidBuf, b0Buf, b1Buf, b2Buf, f0Buf, f1Buf, f2Buf, tmpBuf;
    GlobalTensor<bfloat16_t> inGm, scaleGm, biasGm, outGm;
    GlobalTensor<int32_t> eidGm;
    int64_t numRecv, H;
};

class MoeWeightedCombineOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR ret_buf, GM_ADDR inv_order, GM_ADDR topk_weights, GM_ADDR out,
        int64_t M, int64_t K, int64_t H) {
        retGm.SetGlobalBuffer((__gm__ bfloat16_t*)ret_buf, M * K * H);
        invGm.SetGlobalBuffer((__gm__ int32_t*)inv_order, M * K);
        wGm.SetGlobalBuffer((__gm__ float*)topk_weights, M * K);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, M * H);
        this->M = M;
        this->K = K;
        this->H = H;

        pipe.InitBuffer(invBuf, 16 * sizeof(int32_t));
        pipe.InitBuffer(wBuf, 16 * sizeof(float));
        pipe.InitBuffer(b0Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE * sizeof(float));
        pipe.InitBuffer(accBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<int32_t> invUb = invBuf.Get<int32_t>();
        LocalTensor<float> wUb = wBuf.Get<float>();
        LocalTensor<bfloat16_t> b0 = b0Buf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();

        DataCopyExtParams invCp{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> invPp{false, 0, 0, 0};
        DataCopyExtParams wCp{1, static_cast<uint32_t>(K * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> wPp{false, 0, 0, 0.0f};

        for (int64_t m = cid; m < M; m += cnum) {
            DataCopyPad(invUb, invGm[m * K], invCp, invPp);
            DataCopyPad(wUb, wGm[m * K], wCp, wPp);
            PipeBarrier<PIPE_ALL>();

            for (int64_t off = 0; off < H; off += TILE) {
                int64_t cur = H - off;
                if (cur > TILE) cur = TILE;
                Duplicate(acc, 0.0f, cur);
                PipeBarrier<PIPE_V>();
                for (int64_t k = 0; k < K; ++k) {
                    int64_t pos = static_cast<int64_t>(invUb.GetValue(k));
                    float wk = wUb.GetValue(k);
                    DataCopy(b0, retGm[pos * H + off], cur);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f0, b0, RoundMode::CAST_NONE, cur);
                    PipeBarrier<PIPE_V>();
                    Muls(f0, f0, wk, cur);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, f0, cur);
                    PipeBarrier<PIPE_V>();
                }
                Cast(b0, acc, RoundMode::CAST_RINT, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[m * H + off], b0, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> invBuf, wBuf, b0Buf, f0Buf, accBuf;
    GlobalTensor<bfloat16_t> retGm, outGm;
    GlobalTensor<int32_t> invGm;
    GlobalTensor<float> wGm;
    int64_t M, K, H;
};

extern "C" __global__ __aicore__ void moe_gather_pack_kernel(
    GM_ADDR x, GM_ADDR src_tok_idx, GM_ADDR send_buf, int64_t num_tokens, int64_t H) {
    MoeGatherPackOracle op;
    op.Init(x, src_tok_idx, send_buf, num_tokens, H);
    op.Process();
}

extern "C" __global__ __aicore__ void moe_expert_silu_scale_kernel(
    GM_ADDR recv_buf, GM_ADDR local_expert_ids, GM_ADDR w_scale, GM_ADDR w_bias,
    GM_ADDR y_out, int64_t num_recv, int64_t H) {
    MoeExpertSiluScaleOracle op;
    op.Init(recv_buf, local_expert_ids, w_scale, w_bias, y_out, num_recv, H);
    op.Process();
}

extern "C" __global__ __aicore__ void moe_weighted_combine_kernel(
    GM_ADDR ret_buf, GM_ADDR inv_order, GM_ADDR topk_weights, GM_ADDR out,
    int64_t M, int64_t K, int64_t H) {
    MoeWeightedCombineOracle op;
    op.Init(ret_buf, inv_order, topk_weights, out, M, K, H);
    op.Process();
}

void launch_moe_gather_pack(uint32_t blockDim, void* stream,
                            void* x, void* src_tok_idx, void* send_buf,
                            int64_t num_tokens, int64_t H) {
    moe_gather_pack_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(src_tok_idx),
        reinterpret_cast<uint8_t*>(send_buf), num_tokens, H);
}

void launch_moe_expert_silu_scale(uint32_t blockDim, void* stream,
                                  void* recv_buf, void* local_expert_ids,
                                  void* w_scale, void* w_bias, void* y_out,
                                  int64_t num_recv, int64_t H) {
    moe_expert_silu_scale_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(recv_buf), reinterpret_cast<uint8_t*>(local_expert_ids),
        reinterpret_cast<uint8_t*>(w_scale), reinterpret_cast<uint8_t*>(w_bias),
        reinterpret_cast<uint8_t*>(y_out), num_recv, H);
}

void launch_moe_weighted_combine(uint32_t blockDim, void* stream,
                                 void* ret_buf, void* inv_order,
                                 void* topk_weights, void* out,
                                 int64_t M, int64_t K, int64_t H) {
    moe_weighted_combine_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(ret_buf), reinterpret_cast<uint8_t*>(inv_order),
        reinterpret_cast<uint8_t*>(topk_weights), reinterpret_cast<uint8_t*>(out),
        M, K, H);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_moe_gather_pack(uint32_t blockDim, void* stream,
                            void* x, void* src_tok_idx, void* send_buf,
                            int64_t num_tokens, int64_t H);
void launch_moe_expert_silu_scale(uint32_t blockDim, void* stream,
                                  void* recv_buf, void* local_expert_ids,
                                  void* w_scale, void* w_bias, void* y_out,
                                  int64_t num_recv, int64_t H);
void launch_moe_weighted_combine(uint32_t blockDim, void* stream,
                                 void* ret_buf, void* inv_order,
                                 void* topk_weights, void* out,
                                 int64_t M, int64_t K, int64_t H);

torch::Tensor moe_gather_pack_op(torch::Tensor x, torch::Tensor src_tok_idx) {
    int64_t num_tokens = src_tok_idx.size(0);
    int64_t H = x.size(1);
    auto out = torch::empty({num_tokens, H}, x.options());
    if (num_tokens == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(num_tokens, 40));
    launch_moe_gather_pack(blockDim, stream, x.data_ptr(), src_tok_idx.data_ptr(), out.data_ptr(), num_tokens, H);
    return out;
}

torch::Tensor moe_expert_silu_scale_op(torch::Tensor recv_buf, torch::Tensor local_expert_ids,
                                       torch::Tensor w_scale, torch::Tensor w_bias) {
    int64_t num_recv = recv_buf.size(0);
    int64_t H = recv_buf.size(1);
    auto out = torch::empty({num_recv, H}, recv_buf.options());
    if (num_recv == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(num_recv, 40));
    launch_moe_expert_silu_scale(blockDim, stream, recv_buf.data_ptr(), local_expert_ids.data_ptr(),
                                 w_scale.data_ptr(), w_bias.data_ptr(), out.data_ptr(), num_recv, H);
    return out;
}

torch::Tensor moe_weighted_combine_op(torch::Tensor ret_buf, torch::Tensor inv_order,
                                      torch::Tensor topk_weights) {
    int64_t M = topk_weights.size(0);
    int64_t K = topk_weights.size(1);
    int64_t H = ret_buf.size(1);
    auto out = torch::empty({M, H}, ret_buf.options());
    if (M == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M, 40));
    launch_moe_weighted_combine(blockDim, stream, ret_buf.data_ptr(), inv_order.data_ptr(),
                                topk_weights.data_ptr(), out.data_ptr(), M, K, H);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("moe_gather_pack", &moe_gather_pack_op, "Ascend C MoE Gather & Pack");
    m.def("moe_expert_silu_scale", &moe_expert_silu_scale_op, "Ascend C MoE Local Expert SiLU+Scale");
    m.def("moe_weighted_combine", &moe_weighted_combine_op, "Ascend C MoE Weighted Unpermute & Combine");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def ep4_moe_dispatch_combine(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_w_scale: torch.Tensor,
    expert_w_bias: torch.Tensor,
    num_experts: int,
    group=None,
) -> torch.Tensor:
    M, H = x.shape
    if M == 0:
        return torch.empty((0, H), dtype=x.dtype, device=x.device)
    K = topk_ids.size(1)
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    E_loc = num_experts // world
    dev = x.device

    flat_ids = topk_ids.reshape(-1)
    dst_ranks = torch.div(flat_ids, E_loc, rounding_mode="floor")
    order = torch.argsort(dst_ranks.float(), stable=True)
    sorted_ids = flat_ids[order].to(torch.int32).contiguous()
    sorted_tok = torch.div(order, K, rounding_mode="floor").to(torch.int32).contiguous()

    send_buf = c2a_ext.moe_gather_pack(x, sorted_tok)

    send_counts = torch.bincount(dst_ranks, minlength=world).to(torch.int64)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    sc_list = send_counts.tolist()
    rc_list = recv_counts.tolist()
    tot_recv = sum(rc_list)

    recv_buf = torch.empty((tot_recv, H), dtype=x.dtype, device=dev)
    recv_ids = torch.empty((tot_recv,), dtype=torch.int32, device=dev)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=rc_list, input_split_sizes=sc_list, group=group)
    dist.all_to_all_single(recv_ids, sorted_ids, output_split_sizes=rc_list, input_split_sizes=sc_list, group=group)

    if tot_recv > 0:
        loc_e = (recv_ids - rank * E_loc).to(torch.int32).contiguous()
        y = c2a_ext.moe_expert_silu_scale(recv_buf, loc_e, expert_w_scale, expert_w_bias)
    else:
        y = torch.empty((0, H), dtype=x.dtype, device=dev)

    ret_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(ret_buf, y, output_split_sizes=sc_list, input_split_sizes=rc_list, group=group)

    inv = torch.empty(order.numel(), dtype=torch.int32, device=dev)
    inv[order] = torch.arange(order.numel(), dtype=torch.int32, device=dev)
    return c2a_ext.moe_weighted_combine(ret_buf, inv, topk_weights)
SOL_EOF

bash build.sh
