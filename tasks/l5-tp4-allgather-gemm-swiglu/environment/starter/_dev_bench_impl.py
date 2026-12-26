import math, os, time, torch, torch_npu
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import tp4_allgather_gemm_swiglu

CUBE_PEAK_FLOPS = 313.0e12
HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(x_shard, w_gate, w_up, group=None):
    world = dist.get_world_size(group)
    M_local, K = x_shard.shape
    x_full = torch.empty((world * M_local, K), dtype=x_shard.dtype, device=x_shard.device)
    dist.all_gather_into_tensor(x_full, x_shard, group=group)
    g = F.linear(x_full, w_gate)
    u = F.linear(x_full, w_up)
    return (F.silu(g.float()) * u.float()).to(torch.bfloat16)

def roofline_us(M_local, K, N_local, world=4):
    M = world * M_local
    flops = 2.0 * 2.0 * M * N_local * K
    comm_bytes = (world - 1.0) / world * (M * K * 2.0)
    hbm_bytes = 2.0 * (M * K + 2.0 * N_local * K + M * N_local)
    return max(flops / CUBE_PEAK_FLOPS, comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29651"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("decode_32_k5120_n3584",   32,  5120, 3584),
        ("prefill_128_k5120_n3584", 128, 5120, 3584),
        ("prefill_512_k5120_n3584", 512, 5120, 3584),
    ]
    sps, haps = [], []
    for idx, (name, M_loc, K, N_loc) in enumerate(cases):
        torch.manual_seed(2000 + idx * 10 + rank)
        x_shard = torch.randn(M_loc, K, dtype=torch.bfloat16, device=dev) * 0.05
        w_gate = torch.randn(N_loc, K, dtype=torch.bfloat16, device=dev) * 0.1
        w_up = torch.randn(N_loc, K, dtype=torch.bfloat16, device=dev) * 0.1

        y_ref = ref_eager(x_shard, w_gate, w_up)
        y_op = tp4_allgather_gemm_swiglu(x_shard, w_gate, w_up)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok_local = 1 if torch.allclose(y_op.float(), y_ref.float(), atol=3e-2, rtol=3e-2) else 0
        ok_t = torch.tensor([ok_local], dtype=torch.int32, device=dev)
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

        t_op = bench(lambda: tp4_allgather_gemm_swiglu(x_shard, w_gate, w_up))
        t_eg = bench(lambda: ref_eager(x_shard, w_gate, w_up))
        if rank == 0:
            roof = roofline_us(M_loc, K, N_loc, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} diff={diff:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
