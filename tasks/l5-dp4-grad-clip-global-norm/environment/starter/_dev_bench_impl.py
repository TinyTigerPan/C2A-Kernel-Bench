import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import dp4_grad_clip_global_norm

HBM_PEAK_BPS = 1.6e12

def ref_eager(grad_shard: torch.Tensor, max_norm: float = 1.0, eps: float = 1e-6, group=None):
    dev = grad_shard.device
    if grad_shard.numel() == 0:
        local_sq_sum = torch.zeros((1,), dtype=torch.float32, device=dev)
        local_found_inf = torch.zeros((1,), dtype=torch.int32, device=dev)
    else:
        finite_mask = torch.isfinite(grad_shard)
        local_found_inf = (~finite_mask).any().to(torch.int32).reshape(1)
        safe_grad = torch.where(finite_mask, grad_shard, torch.zeros_like(grad_shard))
        local_sq_sum = (safe_grad * safe_grad).sum(dtype=torch.float32).reshape(1)
    dist.all_reduce(local_sq_sum, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(local_found_inf, op=dist.ReduceOp.MAX, group=group)
    has_inf = local_found_inf.ne(0)
    global_norm_fin = torch.sqrt(local_sq_sum)
    inf_val = torch.full((1,), float("inf"), dtype=torch.float32, device=dev)
    global_norm = torch.where(has_inf, inf_val, global_norm_fin)
    denom = global_norm_fin + float(eps)
    raw_coef = torch.where(denom > 0.0, float(max_norm) / denom, torch.ones_like(denom))
    clip_coef = torch.clamp(raw_coef, max=1.0)
    if grad_shard.numel() == 0:
        grad_clipped = torch.empty((0,), dtype=torch.float32, device=dev)
    else:
        grad_clipped = torch.where(has_inf, torch.zeros_like(grad_shard), grad_shard * clip_coef)
    found_inf = has_inf.to(torch.int32)
    return grad_clipped, global_norm, found_inf

def roofline_us(N_shard: int):
    hbm_bytes = 3.0 * float(N_shard) * 4.0
    return (hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29821"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("fsdp_shard_1m",  1048576),
        ("fsdp_shard_4m",  4194304),
        ("fsdp_shard_16m", 16777216),
    ]
    sps, haps = [], []
    for idx, (name, N_sh) in enumerate(cases):
        torch.manual_seed(14200 + idx * 10 + rank)
        grad_shard = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.01
        grad_ref = grad_shard.clone()

        r_clip, r_norm, r_inf = ref_eager(grad_ref, max_norm=1.0, eps=1e-6)
        o_clip, o_norm, o_inf = dp4_grad_clip_global_norm(grad_shard, max_norm=1.0, eps=1e-6)
        torch.npu.synchronize()
        diff_g = (o_clip - r_clip).abs().max().item()
        diff_n = (o_norm - r_norm).abs().max().item()
        ok_loc = 1 if (
            torch.equal(grad_shard.view(torch.int32), grad_ref.view(torch.int32))
            and o_clip.data_ptr() != grad_shard.data_ptr()
            and torch.equal(o_inf, r_inf)
            and torch.allclose(o_clip, r_clip, atol=1e-4, rtol=1e-4)
            and torch.allclose(o_norm, r_norm, atol=1e-4, rtol=1e-4)
        ) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=6, iters=25):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: dp4_grad_clip_global_norm(grad_shard, max_norm=1.0, eps=1e-6))
        t_eg = bench(lambda: ref_eager(grad_shard, max_norm=1.0, eps=1e-6))
        if rank == 0:
            roof = roofline_us(N_sh)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:16s} | ok={ok_all} diff_g={diff_g:.2e} diff_n={diff_n:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
