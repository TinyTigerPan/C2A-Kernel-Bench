import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "/workspace")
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
    banned = {"exp", "logsumexp", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def ref_eager(local_out, local_lse, group=None):
    world = dist.get_world_size(group)
    all_out = torch.empty((world,) + tuple(local_out.shape), dtype=local_out.dtype, device=local_out.device)
    all_lse = torch.empty((world,) + tuple(local_lse.shape), dtype=local_lse.dtype, device=local_lse.device)
    dist.all_gather_into_tensor(all_out, local_out, group=group)
    dist.all_gather_into_tensor(all_lse, local_lse, group=group)
    valid = all_lse > -1e30
    any_valid = valid.any(dim=0)
    safe_lse = torch.where(valid, all_lse, torch.full_like(all_lse, -1e30))
    lse_max = safe_lse.max(dim=0).values
    w = torch.where(valid, torch.exp(safe_lse - lse_max.unsqueeze(0)), torch.zeros_like(all_lse))
    sum_w = w.sum(dim=0)
    merged_lse = torch.where(any_valid, lse_max + torch.log(sum_w.clamp_min(1e-38)), torch.full_like(lse_max, float("-inf")))
    norm_w = torch.where(any_valid.unsqueeze(0), w / sum_w.clamp_min(1e-38).unsqueeze(0), torch.zeros_like(w))
    merged_out = (all_out.float() * norm_w.unsqueeze(-1)).sum(dim=0).to(torch.bfloat16)
    return merged_out, merged_lse

def check_outputs(o_op, l_op, o_ref, l_ref):
    if o_op.shape != o_ref.shape or l_op.shape != l_ref.shape:
        return False
    if torch.isnan(o_op.float()).any() or torch.isnan(l_op).any():
        return False
    out_ok = torch.allclose(o_op.float(), o_ref.float(), atol=2e-2, rtol=2e-2)
    ref_inf = torch.isneginf(l_ref)
    op_inf = torch.isneginf(l_op)
    if not torch.equal(ref_inf, op_inf):
        return False
    fin = ~ref_inf
    lse_ok = True if not fin.any() else torch.allclose(l_op[fin], l_ref[fin], atol=1e-3, rtol=1e-3)
    return bool(out_ok and lse_ok)

def roofline_us(B, H, S, D, world=4):
    nrows = B * H * S
    per_rank_bytes = nrows * D * 2.0 + nrows * 4.0
    comm_bytes = (world - 1.0) * per_rank_bytes
    hbm_bytes = world * per_rank_bytes + per_rank_bytes
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29679"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import dcp_context_parallel_lse
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    # Edge cases: empty S=0, S=1, partial -inf, all -inf
    edge_specs = [
        ("edge_s0", 2, 16, 0, 128, "normal"),
        ("edge_s1", 1, 17, 1, 128, "normal"),
        ("edge_partial_neginf", 2, 8, 13, 128, "partial_inf"),
        ("edge_all_neginf", 1, 4, 7, 128, "all_inf"),
    ]
    for ename, B, H, S, D, mode in edge_specs:
        torch.manual_seed(500 + S * 10 + rank)
        local_out = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        local_lse = torch.randn(B, H, S, dtype=torch.float32, device=dev) * 2.0
        if mode == "partial_inf":
            if rank >= world // 2:
                local_lse.fill_(float("-inf"))
            else:
                local_lse[:, :, ::3] = float("-inf")
        elif mode == "all_inf":
            local_lse.fill_(float("-inf"))
        try:
            o_op, l_op = dcp_context_parallel_lse(local_out, local_lse)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        if B > 0 and S > 0:
            o_ref, l_ref = ref_eager(local_out, local_lse)
            ok_loc = 1 if check_outputs(o_op, l_op, o_ref, l_ref) else 0
        else:
            ok_loc = 1 if (o_op.shape == (B, H, S, D) and l_op.shape == (B, H, S)) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("decode_b4_h32_s16_d128",    4, 32,   16, 128),
        ("decode_b16_h32_s64_d128",  16, 32,   64, 128),
        ("prefill_b2_h32_s512_d128",  2, 32,  512, 128),
        ("prefill_b2_h32_s2048_d128", 2, 32, 2048, 128),
        ("prefill_b4_h16_s1024_d128", 4, 16, 1024, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, S, D) in enumerate(cases):
        torch.manual_seed(9000 + idx * 10 + rank)
        local_out = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        local_lse = torch.randn(B, H, S, dtype=torch.float32, device=dev) * 2.0 + 1.0
        if rank == 3:
            local_lse[:, :, : S // 4] = float("-inf")

        o_ref, l_ref = ref_eager(local_out, local_lse)
        o_op, l_op = dcp_context_parallel_lse(local_out, local_lse)
        torch.npu.synchronize()
        ok_loc = 1 if check_outputs(o_op, l_op, o_ref, l_ref) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name})
            dist.destroy_process_group()
            return

        def bench(fn, warmup=6, iters=25):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: dcp_context_parallel_lse(local_out, local_lse))
        t_eg = bench(lambda: ref_eager(local_out, local_lse))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(B, H, S, D, world)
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
