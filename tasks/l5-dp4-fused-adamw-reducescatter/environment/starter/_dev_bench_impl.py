import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import dp4_fused_adamw_reducescatter

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(
    grad_full, param_fp32_shard, exp_avg_shard, exp_avg_sq_shard,
    lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, step=1, group=None
):
    N_total = grad_full.numel()
    world = dist.get_world_size(group)
    N_shard = N_total // world
    if N_total == 0:
        return (
            torch.empty((0,), dtype=grad_full.dtype, device=grad_full.device),
            param_fp32_shard.clone(),
            exp_avg_shard.clone(),
            exp_avg_sq_shard.clone(),
        )
    grad_shard = torch.empty((N_shard,), dtype=grad_full.dtype, device=grad_full.device)
    dist.reduce_scatter_tensor(grad_shard, grad_full.contiguous(), op=dist.ReduceOp.SUM, group=group)
    g = grad_shard.float() * (1.0 / world)
    m_new = beta1 * exp_avg_shard + (1.0 - beta1) * g
    v_new = beta2 * exp_avg_sq_shard + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)
    step_size = lr / bc1
    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
    p_new = param_fp32_shard * (1.0 - lr * weight_decay) - step_size * (m_new / (torch.sqrt(v_new) * inv_sqrt_bc2 + eps))
    p_bf16_shard = p_new.to(torch.bfloat16)
    param_bf16_full = torch.empty((N_total,), dtype=torch.bfloat16, device=grad_full.device)
    dist.all_gather_into_tensor(param_bf16_full, p_bf16_shard, group=group)
    return param_bf16_full, p_new, m_new, v_new

def roofline_us(N_total, world=4):
    N_shard = N_total // world
    comm_bytes = 2.0 * ((world - 1.0) / world) * (N_total * 2.0)
    hbm_bytes = (N_shard * 2.0) + (6.0 * N_shard * 4.0) + (N_shard * 2.0)
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29761"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("fsdp_2m",  2097152),
        ("fsdp_8m",  8388608),
        ("fsdp_16m", 16777216),
    ]
    sps, haps = [], []
    for idx, (name, N_tot) in enumerate(cases):
        N_sh = N_tot // world
        torch.manual_seed(11100 + idx * 10 + rank)
        g_full = torch.randn(N_tot, dtype=torch.bfloat16, device=dev) * 0.1
        p_sh = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.5
        m_sh = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.01
        v_sh = torch.rand(N_sh, dtype=torch.float32, device=dev) * 0.01 + 1e-5

        r_bf16, r_p, r_m, r_v = ref_eager(g_full, p_sh, m_sh, v_sh, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10)
        o_bf16, o_p, o_m, o_v = dp4_fused_adamw_reducescatter(g_full, p_sh, m_sh, v_sh, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10)
        torch.npu.synchronize()
        d_p = (o_p - r_p).abs().max().item()
        ok_loc = 1 if (
            torch.allclose(o_bf16.float(), r_bf16.float(), atol=2e-2, rtol=2e-2)
            and torch.allclose(o_p, r_p, atol=5e-4, rtol=5e-4)
            and torch.allclose(o_m, r_m, atol=5e-4, rtol=5e-4)
            and torch.allclose(o_v, r_v, atol=5e-4, rtol=5e-4)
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

        t_op = bench(lambda: dp4_fused_adamw_reducescatter(g_full, p_sh, m_sh, v_sh, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10))
        t_eg = bench(lambda: ref_eager(g_full, p_sh, m_sh, v_sh, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10))
        if rank == 0:
            roof = roofline_us(N_tot, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:12s} | ok={ok_all} diff_p={d_p:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
