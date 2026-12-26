import math, os, time
import torch, torch_npu
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import tp4_gemm_reducescatter_rms

CUBE_PEAK_FLOPS = 313.0e12
HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(x_local, w_local, res_shard, gamma, eps=1e-6, group=None):
    world = dist.get_world_size(group)
    partial = F.linear(x_local, w_local)
    scattered = torch.empty((x_local.size(0) // world, w_local.size(0)), dtype=x_local.dtype, device=x_local.device)
    dist.reduce_scatter_tensor(scattered, partial, group=group)
    upd_fp32 = scattered.float() + res_shard.float()
    upd = upd_fp32.to(torch.bfloat16)
    norm = (upd_fp32 * torch.rsqrt(upd_fp32.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()).to(torch.bfloat16)
    return norm, upd

def roofline_us(M, N, K_local, world=4):
    flops = 2.0 * M * N * K_local
    comm_bytes = (world - 1.0) / world * (M * N * 2.0)
    m_shard = M / world
    hbm_bytes = 2.0 * (M * K_local + N * K_local + m_shard * N + N + 2.0 * m_shard * N)
    return max(flops / CUBE_PEAK_FLOPS, comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29701"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("decode_128_n7168_k2048",   128,  7168, 2048),
        ("prefill_512_n7168_k2048",  512,  7168, 2048),
        ("prefill_2048_n7168_k2048", 2048, 7168, 2048),
    ]
    sps, haps = [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(100 + idx)
        gamma = torch.randn(N, dtype=torch.bfloat16, device=dev)
        torch.manual_seed(1000 + idx * 10 + rank)
        x_local = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.05
        w_local = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.1
        res_shard = torch.randn(M // world, N, dtype=torch.bfloat16, device=dev) * 0.5

        n_ref, u_ref = ref_eager(x_local, w_local, res_shard, gamma)
        n_op, u_op = tp4_gemm_reducescatter_rms(x_local, w_local, res_shard, gamma)
        torch.npu.synchronize()
        dn = (n_op.float() - n_ref.float()).abs().max().item()
        du = (u_op.float() - u_ref.float()).abs().max().item()
        ok_loc = 1 if (torch.allclose(n_op.float(), n_ref.float(), atol=5e-2, rtol=5e-2) and
                       torch.allclose(u_op.float(), u_ref.float(), atol=5e-2, rtol=5e-2)) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=5, iters=20):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: tp4_gemm_reducescatter_rms(x_local, w_local, res_shard, gamma))
        t_eg = bench(lambda: ref_eager(x_local, w_local, res_shard, gamma))
        if rank == 0:
            roof = roofline_us(M, N, K, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} dn={dn:.2e} du={du:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
