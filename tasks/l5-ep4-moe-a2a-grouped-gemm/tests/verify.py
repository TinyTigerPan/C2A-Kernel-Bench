import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "/workspace")
CUBE_PEAK_FLOPS = 313.0e12
HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def write_result(reward_num: dict, details: dict):
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(reward_num, f, indent=2)
    with open("/logs/verifier/details.json", "w") as f:
        json.dump(details, f, indent=2)

def check_anti_cheat():
    import _c2a_anticheat as _c2a_ac
    sol_path = "/workspace/solution.py"
    if not os.path.exists(sol_path):
        return False, "solution.py missing"
    py_files = _c2a_ac.collect_imported_py(sol_path, "/workspace")
    banned = {"addmm", "bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_distribute_combine", "npu_moe_distribute_dispatch", "npu_moe_gating_top_k", "npu_moe_token_permute", "npu_moe_token_unpermute", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sigmoid", "silu"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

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

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29729"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import ep4_moe_a2a_grouped_gemm
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    for ename, M, H, E, K in [("edge_m0", 0, 1024, 16, 2), ("edge_m1", 1, 1024, 16, 2), ("edge_m17", 17, 1024, 16, 2)]:
        E_loc = E // world
        torch.manual_seed(8100 + M * 10 + rank)
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        if M == 1:
            ids_list = [((rank + k) % world) * E_loc + (k % E_loc) for k in range(K)]
            topk_ids = torch.tensor([ids_list], dtype=torch.int32, device=dev)
        else:
            topk_ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        topk_w = torch.softmax(torch.randn(M, K, dtype=torch.float32, device=dev), dim=-1) if M > 0 else torch.empty((0, K), dtype=torch.float32, device=dev)
        scale = 1.0 / math.sqrt(H)
        w_gate = (torch.randn(E_loc, H, H, dtype=torch.bfloat16, device=dev) * scale).contiguous()
        w_up = (torch.randn(E_loc, H, H, dtype=torch.bfloat16, device=dev) * scale).contiguous()
        try:
            y_op = ep4_moe_a2a_grouped_gemm(x, topk_ids, topk_w, w_gate, w_up, E)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        if M > 0:
            y_ref = ref_eager(x, topk_ids, topk_w, w_gate, w_up, E)
            ok_loc = 1 if torch.allclose(y_op.float(), y_ref.float(), atol=5e-2, rtol=5e-2) else 0
        else:
            ok_loc = 1 if (y_op.shape == (0, H)) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("decode_32_h1024_e16_k2",    32,   1024, 16, 2),
        ("decode_128_h1024_e16_k2",   128,  1024, 16, 2),
        ("prefill_256_h1024_e32_k2",  256,  1024, 32, 2),
        ("prefill_512_h2048_e16_k2",  512,  2048, 16, 2),
        ("prefill_1024_h2048_e32_k2", 1024, 2048, 32, 2),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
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
        ok_loc = 1 if torch.allclose(y_op.float(), y_ref.float(), atol=5e-2, rtol=5e-2) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name})
            dist.destroy_process_group()
            return

        def bench(fn, warmup=6, iters=20):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: ep4_moe_a2a_grouped_gemm(x, topk_ids, topk_w, w_gate, w_up, E))
        t_eg = bench(lambda: ref_eager(x, topk_ids, topk_w, w_gate, w_up, E))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(M, H, E, K, world)
            sp = t_eg_m / t_op_m
            hap = min(100.0, roof / t_op_m * 100.0)
            h100_us = h100_base[name]["h100_2gpu_nccl_us"]
            h_ratio = h100_us / t_op_m
            sps.append(sp); haps.append(hap); ops.append(t_op_m); hratios.append(h_ratio)
            per_case.append({
                "name": name, "ascend_op_us": round(t_op_m, 3), "ascend_eager_us": round(t_eg_m, 3),
                "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
                "speedup_vs_eager": round(sp, 3), "h100_2gpu_nccl_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
            })

    if rank == 0:
        gm = lambda xs: math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs))
        gm_sp = round(gm(sps), 4)
        gm_hap = round(gm(haps), 2)
        gm_op = round(gm(ops), 3)
        gm_hr = round(gm(hratios), 4)
        import _c2a_anticheat as _c2a_ac
        _rt_ok, _rt_msg = _c2a_ac.check_runtime_invoked()
        if not _rt_ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": _rt_msg})
            return
        write_result({
            "reward": gm_sp, "correctness": 1.0, "anti_cheat_pass": 1.0,
            "geomean_speedup_vs_eager": gm_sp, "geomean_hap_pct": gm_hap,
            "ascend_geomean_us": gm_op, "geomean_h100_over_ascend": gm_hr,
        }, {"anti_cheat_msg": ac_msg, "per_case": per_case})
    dist.destroy_process_group()

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    mp.spawn(verify_worker, args=(4, ac_msg), nprocs=4, join=True)

if __name__ == "__main__":
    main()
