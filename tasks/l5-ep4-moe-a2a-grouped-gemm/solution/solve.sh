#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'MATMUL_EOF' > csrc/matmul_kernel.cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <cstdint>

using namespace AscendC;

class CubeLinearOracle {
public:
    __aicore__ inline CubeLinearOracle() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                int32_t M, int32_t N, int32_t K,
                                int32_t tileM, int32_t tileN,
                                const TCubeTiling& tiling) {
        this->M = M;
        this->N = N;
        this->K = K;
        this->tileM = tileM;
        this->tileN = tileN;
        aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a, (int64_t)M * K);
        bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b, (int64_t)N * K);
        cGm.SetGlobalBuffer((__gm__ bfloat16_t*)c, (int64_t)M * N);
        mm.Init(&tiling, &pipe);
    }

    __aicore__ inline void Process() {
        int32_t mTiles = (M + tileM - 1) / tileM;
        int32_t nTiles = (N + tileN - 1) / tileN;
        int32_t totalTiles = mTiles * nTiles;
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();

        for (int32_t t = cid; t < totalTiles; t += cnum) {
            int32_t mt = t / nTiles;
            int32_t nt = t % nTiles;
            int32_t mOff = mt * tileM;
            int32_t nOff = nt * tileN;
            int32_t curM = (M - mOff) < tileM ? (M - mOff) : tileM;
            int32_t curN = (N - nOff) < tileN ? (N - nOff) : tileN;

            mm.SetTail(curM, curN, K);
            mm.SetTensorA(aGm[(int64_t)mOff * K], false);
            mm.SetTensorB(bGm[(int64_t)nOff * K], true);
            mm.IterateAll(cGm[(int64_t)mOff * N + nOff]);
            mm.End();
        }
    }

    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType> mm;
    TPipe pipe;
private:
    GlobalTensor<bfloat16_t> aGm, bGm, cGm;
    int32_t M, N, K, tileM, tileN;
};

extern "C" __global__ __aicore__ void cube_linear_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c,
    int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
    TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeLinearOracle op;
    op.Init(a, b, c, M, N, K, tileM, tileN, tiling);
    op.Process();
}

void launch_cube_linear(uint32_t blockDim, void* stream,
                        void* a, void* b, void* c,
                        int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                        TCubeTiling* tiling) {
    cube_linear_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a), reinterpret_cast<uint8_t*>(b),
        reinterpret_cast<uint8_t*>(c), M, N, K, tileM, tileN, tiling);
}
MATMUL_EOF

cat << 'GATHER_EOF' > csrc/gather_kernel.cpp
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

extern "C" __global__ __aicore__ void moe_gather_pack_kernel(
    GM_ADDR x, GM_ADDR src_tok_idx, GM_ADDR send_buf, int64_t num_tokens, int64_t H) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MoeGatherPackOracle op;
    op.Init(x, src_tok_idx, send_buf, num_tokens, H);
    op.Process();
}

void launch_moe_gather_pack(uint32_t blockDim, void* stream,
                            void* x, void* src_tok_idx, void* send_buf,
                            int64_t num_tokens, int64_t H) {
    moe_gather_pack_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(src_tok_idx),
        reinterpret_cast<uint8_t*>(send_buf), num_tokens, H);
}
GATHER_EOF

cat << 'SWIGLU_EOF' > csrc/swiglu_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t SWIGLU_TILE = 1024;

class FusedSwiGluOracle {
public:
    __aicore__ inline void Init(GM_ADDR gate, GM_ADDR up, GM_ADDR out, int64_t total_elems) {
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate, total_elems);
        upGm.SetGlobalBuffer((__gm__ bfloat16_t*)up, total_elems);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, total_elems);
        this->totalElems = total_elems;

        pipe.InitBuffer(bgBuf, SWIGLU_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(buBuf, SWIGLU_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(fgBuf, SWIGLU_TILE * sizeof(float));
        pipe.InitBuffer(fuBuf, SWIGLU_TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf, SWIGLU_TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalTiles = (totalElems + SWIGLU_TILE - 1) / SWIGLU_TILE;

        LocalTensor<bfloat16_t> bg = bgBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bu = buBuf.Get<bfloat16_t>();
        LocalTensor<float> fg = fgBuf.Get<float>();
        LocalTensor<float> fu = fuBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();

        for (int64_t t = cid; t < totalTiles; t += cnum) {
            int64_t off = t * SWIGLU_TILE;
            int64_t cur = totalElems - off;
            if (cur > SWIGLU_TILE) cur = SWIGLU_TILE;
            DataCopy(bg, gateGm[off], cur);
            DataCopy(bu, upGm[off], cur);
            PipeBarrier<PIPE_ALL>();

            Cast(fg, bg, RoundMode::CAST_NONE, cur);
            Cast(fu, bu, RoundMode::CAST_NONE, cur);
            PipeBarrier<PIPE_V>();

            Muls(tmp, fg, -1.0f, cur);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, cur);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, cur);
            PipeBarrier<PIPE_V>();
            Div(tmp, fg, tmp, cur);
            PipeBarrier<PIPE_V>();
            Mul(tmp, tmp, fu, cur);
            PipeBarrier<PIPE_V>();

            Cast(bg, tmp, RoundMode::CAST_RINT, cur);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[off], bg, cur);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bgBuf, buBuf, fgBuf, fuBuf, tmpBuf;
    GlobalTensor<bfloat16_t> gateGm, upGm, outGm;
    int64_t totalElems;
};

extern "C" __global__ __aicore__ void fused_swiglu_kernel(
    GM_ADDR gate, GM_ADDR up, GM_ADDR out, int64_t total_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FusedSwiGluOracle op;
    op.Init(gate, up, out, total_elems);
    op.Process();
}

void launch_fused_swiglu(uint32_t blockDim, void* stream,
                         void* gate, void* up, void* out, int64_t total_elems) {
    fused_swiglu_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate), reinterpret_cast<uint8_t*>(up),
        reinterpret_cast<uint8_t*>(out), total_elems);
}
SWIGLU_EOF

cat << 'COMBINE_EOF' > csrc/combine_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 512;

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
                    Axpy(acc, f0, wk, cur);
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

extern "C" __global__ __aicore__ void moe_weighted_combine_kernel(
    GM_ADDR ret_buf, GM_ADDR inv_order, GM_ADDR topk_weights, GM_ADDR out,
    int64_t M, int64_t K, int64_t H) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MoeWeightedCombineOracle op;
    op.Init(ret_buf, inv_order, topk_weights, out, M, K, H);
    op.Process();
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
COMBINE_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "lib/matmul/matmul_tiling.h"
#include <cstdint>
#include <unordered_map>

void launch_cube_linear(uint32_t blockDim, void* stream,
                        void* a, void* b, void* c,
                        int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                        TCubeTiling* tiling);
void launch_moe_gather_pack(uint32_t blockDim, void* stream,
                            void* x, void* src_tok_idx, void* send_buf,
                            int64_t num_tokens, int64_t H);
void launch_fused_swiglu(uint32_t blockDim, void* stream,
                         void* gate, void* up, void* out, int64_t total_elems);
void launch_moe_weighted_combine(uint32_t blockDim, void* stream,
                                 void* ret_buf, void* inv_order,
                                 void* topk_weights, void* out,
                                 int64_t M, int64_t K, int64_t H);

namespace {
struct TilingKey {
    int32_t M, N, K;
    bool operator==(const TilingKey& o) const { return M == o.M && N == o.N && K == o.K; }
};
struct TilingKeyHash {
    size_t operator()(const TilingKey& k) const {
        return ((size_t)k.M * 1000003ULL) ^ ((size_t)k.N * 10007ULL) ^ (size_t)k.K;
    }
};
struct CachedTiling {
    TCubeTiling tiling;
    int32_t tileM, tileN;
    uint32_t blockDim;
};
std::unordered_map<TilingKey, CachedTiling, TilingKeyHash> g_tiling_cache;
} // namespace

torch::Tensor cube_linear_op(torch::Tensor x, torch::Tensor w) {
    int32_t M = static_cast<int32_t>(x.size(0));
    int32_t K = static_cast<int32_t>(x.size(1));
    int32_t N = static_cast<int32_t>(w.size(0));
    auto out = torch::empty({M, N}, x.options());
    if (M == 0) return out;

    TilingKey key{M, N, K};
    auto it = g_tiling_cache.find(key);
    if (it == g_tiling_cache.end()) {
        int32_t tileM = std::min<int32_t>(M, 128);
        int32_t tileN = std::min<int32_t>(N, 256);
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        matmul_tiling::MatmulApiTiling mmTiling(*ascendcPlatform);
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, true);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetBias(false);
        mmTiling.SetOrgShape(M, N, K);
        mmTiling.SetShape(tileM, tileN, K);
        mmTiling.SetBufferSpace(-1, -1, -1);
        CachedTiling ct{};
        int64_t ret = mmTiling.GetTiling(ct.tiling);
        TORCH_CHECK(ret != -1, "MatmulApiTiling GetTiling failed for M=", M, " N=", N, " K=", K);
        ct.tileM = tileM;
        ct.tileN = tileN;
        int32_t totalTiles = ((M + tileM - 1) / tileM) * ((N + tileN - 1) / tileN);
        ct.blockDim = static_cast<uint32_t>(std::min<int32_t>(totalTiles, 20));
        it = g_tiling_cache.emplace(key, ct).first;
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_cube_linear(it->second.blockDim, stream,
                       x.data_ptr(), w.data_ptr(), out.data_ptr(),
                       M, N, K, it->second.tileM, it->second.tileN, &it->second.tiling);
    return out;
}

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

torch::Tensor fused_swiglu_op(torch::Tensor gate, torch::Tensor up) {
    int64_t total_elems = gate.numel();
    auto out = torch::empty_like(gate);
    if (total_elems == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t tiles = (total_elems + 1023) / 1024;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(tiles, 40));
    launch_fused_swiglu(blockDim, stream, gate.data_ptr(), up.data_ptr(), out.data_ptr(), total_elems);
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
    m.def("cube_linear", &cube_linear_op, "Ascend C Cube Linear BF16");
    m.def("moe_gather_pack", &moe_gather_pack_op, "MoE Gather & Pack");
    m.def("fused_swiglu", &fused_swiglu_op, "Ascend C Fused SwiGLU");
    m.def("moe_weighted_combine", &moe_weighted_combine_op, "MoE Weighted Combine");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def ep4_moe_a2a_grouped_gemm(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    num_experts: int,
    group=None,
) -> torch.Tensor:
    M, H = x.shape
    if M == 0:
        return torch.empty((0, H), dtype=x.dtype, device=x.device)
    K = topk_ids.size(1)
    world = dist.get_world_size(group)
    E_loc = num_experts // world
    dev = x.device

    # Sort by global expert id = dst_rank * E_loc + e_loc (sorts by dst_rank AND local expert!)
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids.float(), stable=True)
    sorted_tok = torch.div(order, K, rounding_mode="floor").to(torch.int32).contiguous()
    send_buf = c2a_ext.moe_gather_pack(x.contiguous(), sorted_tok)

    # Single [world, E_loc] count matrix All-to-All eliminates recv_ids collective!
    send_ecounts = torch.bincount(flat_ids, minlength=num_experts).to(torch.int64).view(world, E_loc).contiguous()
    recv_ecounts = torch.empty_like(send_ecounts)
    dist.all_to_all_single(recv_ecounts, send_ecounts, group=group)

    sc_list = send_ecounts.sum(dim=1).tolist()
    rc_list = recv_ecounts.sum(dim=1).tolist()
    e_totals = recv_ecounts.sum(dim=0).tolist()
    tot_recv = sum(rc_list)

    recv_buf = torch.empty((tot_recv, H), dtype=x.dtype, device=dev)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=rc_list, input_split_sizes=sc_list, group=group)

    if tot_recv > 0:
        # Reconstruct local expert ids from recv_ecounts (zero extra comm) and group contiguously by local expert
        base_e = torch.arange(E_loc, dtype=torch.int32, device=dev).repeat(world)
        loc_e = torch.repeat_interleave(base_e, recv_ecounts.reshape(-1))
        e_order = torch.argsort(loc_e.float(), stable=True)
        grouped_x = c2a_ext.moe_gather_pack(recv_buf, e_order.to(torch.int32).contiguous())

        grouped_g = torch.empty_like(grouped_x)
        grouped_u = torch.empty_like(grouped_x)
        off = 0
        for e in range(E_loc):
            cnt = int(e_totals[e])
            if cnt > 0:
                xe = grouped_x[off:off + cnt]
                grouped_g[off:off + cnt] = c2a_ext.cube_linear(xe, w_gate[e])
                grouped_u[off:off + cnt] = c2a_ext.cube_linear(xe, w_up[e])
                off += cnt
        grouped_y = c2a_ext.fused_swiglu(grouped_g, grouped_u)

        inv_e = torch.empty(tot_recv, dtype=torch.int32, device=dev)
        inv_e[e_order] = torch.arange(tot_recv, dtype=torch.int32, device=dev)
        y = c2a_ext.moe_gather_pack(grouped_y, inv_e)
    else:
        y = torch.empty((0, H), dtype=x.dtype, device=dev)

    ret_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(ret_buf, y, output_split_sizes=sc_list, input_split_sizes=rc_list, group=group)

    inv = torch.empty(order.numel(), dtype=torch.int32, device=dev)
    inv[order] = torch.arange(order.numel(), dtype=torch.int32, device=dev)
    return c2a_ext.moe_weighted_combine(ret_buf, inv.contiguous(), topk_weights.contiguous())
SOL_EOF

bash build.sh
