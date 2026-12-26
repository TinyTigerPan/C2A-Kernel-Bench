import math, os, time
import torch, torch_npu
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import ep4_moe_a2a_grouped_gemm

CUBE_PEAK_FLOPS = 313.0e12
HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(x, topk_ids, topk_weights, w_gate, w_up, num_experts, group=None):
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
    sorted_ids = flat_ids[order]
    sorted_tok = torch.div(order, K, rounding_mode="floor")
    send_buf = x[sorted_tok].contiguous()

    send_counts = torch.bincount(dst_ranks, minlength=world).to(torch.int64)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    sc_list = send_counts.tolist()
    rc_list = recv_counts.tolist()
    tot_recv = sum(rc_list)

    recv_buf = torch.empty((tot_recv, H), dtype=x.dtype, device=dev)
    recv_ids = torch.empty((tot_recv,), dtype=torch.int32, device=dev)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=rc_list, input_split_sizes=sc_list, group=group)
    dist.all_to_all_single(recv_ids, sorted_ids.contiguous(), output_split_sizes=rc_list, input_split_sizes=sc_list, group=group)

    if tot_recv > 0:
        loc_e = recv_ids - rank * E_loc
        y = torch.empty_like(recv_buf)
        for e in range(E_loc):
            mask = (loc_e == e)
            if mask.any():
                xe = recv_buf[mask]
                ge = F.linear(xe, w_gate[e])
                ue = F.linear(xe, w_up[e])
                y[mask] = (F.silu(ge.float()) * ue.float()).to(torch.bfloat16)
    else:
        y = torch.empty((0, H), dtype=x.dtype, device=dev)

    ret_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(ret_buf, y, output_split_sizes=sc_list, input_split_sizes=rc_list, group=group)

    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=dev)
    unperm = ret_buf[inv].view(M, K, H).float()
    return (unperm * topk_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

def roofline_us(M, H, E, K, world=4):
    E_loc = E // world
    comm_bytes = 2.0 * ((world - 1.0) / world) * (M * K * H * 2.0)
    flops = 4.0 * (M * K) * H * H
    hbm_bytes = (M * H + 4.0 * M * K * H + 2.0 * E_loc * H * H + M * H) * 2.0
    return max(flops / CUBE_PEAK_FLOPS, comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29721"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("decode_128_h1024_e16_k2",   128,  1024, 16, 2),
        ("prefill_512_h2048_e16_k2",  512,  2048, 16, 2),
        ("prefill_1024_h2048_e32_k2", 1024, 2048, 32, 2),
    ]
    sps, haps = [], []
    for idx, (name, M, H, E, K) in enumerate(cases):
        E_loc = E // world
        torch.manual_seed(10700 + idx * 10 + rank)
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        topk_ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        topk_w = torch.softmax(torch.randn(M, K, dtype=torch.float32, device=dev), dim=-1)
        scale = 1.0 / math.sqrt(H)
        w_gate = (torch.randn(E_loc, H, H, dtype=torch.bfloat16, device=dev) * scale).contiguous()
        w_up = (torch.randn(E_loc, H, H, dtype=torch.bfloat16, device=dev) * scale).contiguous()

        y_ref = ref_eager(x, topk_ids, topk_w, w_gate, w_up, E)
        y_op = ep4_moe_a2a_grouped_gemm(x, topk_ids, topk_w, w_gate, w_up, E)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok_loc = 1 if torch.allclose(y_op.float(), y_ref.float(), atol=5e-2, rtol=5e-2) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=5, iters=15):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: ep4_moe_a2a_grouped_gemm(x, topk_ids, topk_w, w_gate, w_up, E))
        t_eg = bench(lambda: ref_eager(x, topk_ids, topk_w, w_gate, w_up, E))
        if rank == 0:
            roof = roofline_us(M, H, E, K, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} diff={diff:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
