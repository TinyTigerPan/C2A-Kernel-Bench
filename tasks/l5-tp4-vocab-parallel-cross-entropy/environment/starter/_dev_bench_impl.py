import math
import os
import time
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import tp4_vocab_parallel_cross_entropy

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9


def ref_eager(vocab_logits, targets, ignore_index=-100, group=None):
    M, V_local = vocab_logits.shape
    dev = vocab_logits.device
    if M == 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    rank = dist.get_rank(group)
    vocab_start = rank * V_local
    vocab_end = vocab_start + V_local

    logits_f32 = vocab_logits.float()
    global_max = logits_f32.max(dim=-1).values
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)

    in_range = (targets != ignore_index) & (targets >= vocab_start) & (targets < vocab_end)
    local_idx = torch.where(in_range, targets - vocab_start, torch.zeros_like(targets))
    gathered = logits_f32.gather(1, local_idx.unsqueeze(1)).squeeze(1)
    target_logit = torch.where(in_range, gathered, torch.zeros_like(gathered))
    dist.all_reduce(target_logit, op=dist.ReduceOp.SUM, group=group)

    sum_exp = torch.exp(logits_f32 - global_max.unsqueeze(1)).sum(dim=-1)
    dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=group)

    loss = (global_max - target_logit) + torch.log(sum_exp)
    loss = torch.where(targets == ignore_index, torch.zeros_like(loss), loss)
    return loss


def roofline_us(M, V_local, world=4):
    # Theoretical 1-pass lower bound: read BF16 logits once + targets + write FP32 loss,
    # plus 3 FP32 [M] AllReduces over HCCS.
    hbm_bytes = (M * V_local * 2.0) + (M * 8.0) + (M * 4.0)
    comm_bytes = 3.0 * 2.0 * ((world - 1.0) / world) * (M * 4.0)
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6


def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29822"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("ce_m128_v32k",  128, 8192),
        ("ce_m512_v128k", 512, 32064),
        ("ce_m256_v152k", 256, 38016),
    ]
    sps, haps = [], []
    for idx, (name, M, V_local) in enumerate(cases):
        torch.manual_seed(12100 + idx * 10 + rank)
        logits = (torch.randn((M, V_local), dtype=torch.float32, device=dev) * 2.0).to(torch.bfloat16)
        gen = torch.Generator()
        gen.manual_seed(22100 + idx * 10)
        targets = torch.randint(0, world * V_local, (M,), dtype=torch.int64, generator=gen).to(dev)
        targets[::17] = -100
        dist.broadcast(targets, src=0)

        ref = ref_eager(logits.clone(), targets.clone(), ignore_index=-100)
        out = tp4_vocab_parallel_cross_entropy(logits, targets, ignore_index=-100)
        torch.npu.synchronize()
        diff = (out - ref).abs().max().item()
        ok_loc = 1 if (
            out.shape == (M,)
            and out.dtype == torch.float32
            and torch.isfinite(out).all().item()
            and torch.allclose(out, ref, atol=2e-4, rtol=2e-4)
        ) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=6, iters=25):
            for _ in range(warmup):
                fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: tp4_vocab_parallel_cross_entropy(logits, targets, ignore_index=-100))
        t_eg = bench(lambda: ref_eager(logits, targets, ignore_index=-100))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(M, V_local, world)
            sp = t_eg_m / t_op_m
            hap = min(100.0, roof / t_op_m * 100.0)
            sps.append(sp)
            haps.append(hap)
            print(
                f"[DEV] {name:14s} | ok={ok_all} diff={diff:.2e} | "
                f"op={t_op_m:7.1f}us eager={t_eg_m:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)",
                flush=True,
            )

    if rank == 0:
        gm_sp = math.exp(sum(math.log(max(x, 1e-9)) for x in sps) / len(sps))
        gm_hap = math.exp(sum(math.log(max(x, 1e-6)) for x in haps) / len(haps))
        print(f"[DEV] Geomean speedup={gm_sp:.3f}x | Geomean HAP={gm_hap:.1f}%", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
