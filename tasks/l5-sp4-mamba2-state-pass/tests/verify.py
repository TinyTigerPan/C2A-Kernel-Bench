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
    banned = {"bmm", "cumsum", "einsum", "exp", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "tensordot"}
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

def ref_eager(y_local, C_local, dA_cumsum_local, chunk_state_local, chunk_decay_local, group=None):
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    B, H, P, N_st = chunk_state_local.shape
    all_states = torch.empty((world, B, H, P, N_st), dtype=chunk_state_local.dtype, device=chunk_state_local.device)
    all_decays = torch.empty((world, B, H), dtype=chunk_decay_local.dtype, device=chunk_decay_local.device)
    dist.all_gather_into_tensor(all_states, chunk_state_local.contiguous(), group=group)
    dist.all_gather_into_tensor(all_decays, chunk_decay_local.contiguous(), group=group)

    h_init = torch.zeros((B, H, P, N_st), dtype=torch.float32, device=y_local.device)
    for r in range(rank):
        h_init = all_decays[r].unsqueeze(-1).unsqueeze(-1) * h_init + all_states[r]
    final_state = all_decays[rank].unsqueeze(-1).unsqueeze(-1) * h_init + all_states[rank]
    if y_local.size(1) == 0:
        return y_local.clone(), final_state
    corr = torch.einsum("bhpn,bthn->bthp", h_init, C_local)
    y_global = y_local + torch.exp(dA_cumsum_local).unsqueeze(-1) * corr
    return y_global, final_state

def roofline_us(B, S, H, P, N_st, world=4):
    comm_bytes = ((world - 1.0) / world) * (world * (B * H * P * N_st + B * H) * 4.0)
    hbm_bytes = (2.0 * B * S * H * P + B * S * H * N_st + B * S * H + (world + 1.0) * B * H * P * N_st) * 4.0
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29749"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import sp4_mamba2_state_pass
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    for ename, B, S, H, P, N_st in [("edge_s0", 2, 0, 16, 64, 64), ("edge_s1", 1, 1, 16, 64, 64), ("edge_s17", 2, 17, 16, 64, 64)]:
        torch.manual_seed(8300 + S * 10 + rank)
        y_loc = torch.randn(B, S, H, P, dtype=torch.float32, device=dev) * 0.5
        C_loc = torch.randn(B, S, H, N_st, dtype=torch.float32, device=dev) * (1.0 / math.sqrt(N_st))
        dA_cs = -torch.rand(B, S, H, dtype=torch.float32, device=dev).cumsum(dim=1) * 0.01 if S > 0 else torch.empty((B, 0, H), dtype=torch.float32, device=dev)
        c_st = torch.randn(B, H, P, N_st, dtype=torch.float32, device=dev) * 0.25
        c_dec = torch.exp(-torch.rand(B, H, dtype=torch.float32, device=dev) * 0.5)
        try:
            y_op, f_op = sp4_mamba2_state_pass(y_loc, C_loc, dA_cs, c_st, c_dec)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        y_ref, f_ref = ref_eager(y_loc, C_loc, dA_cs, c_st, c_dec)
        ok_loc = 1 if (y_op.shape == y_ref.shape and torch.allclose(f_op, f_ref, atol=1e-4, rtol=1e-4) and (S == 0 or torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4))) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("sp4_b2_s128_h16_p64_n64", 2, 128, 16, 64, 64),
        ("sp4_b4_s128_h16_p64_n64", 4, 128, 16, 64, 64),
        ("sp4_b2_s256_h16_p64_n64", 2, 256, 16, 64, 64),
        ("sp4_b4_s256_h16_p64_n64", 4, 256, 16, 64, 64),
        ("sp4_b4_s512_h16_p64_n64", 4, 512, 16, 64, 64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, S, H, P, N_st) in enumerate(cases):
        torch.manual_seed(10900 + idx * 10 + rank)
        y_loc = torch.randn(B, S, H, P, dtype=torch.float32, device=dev) * 0.5
        C_loc = torch.randn(B, S, H, N_st, dtype=torch.float32, device=dev) * (1.0 / math.sqrt(N_st))
        dA_cs = -torch.rand(B, S, H, dtype=torch.float32, device=dev).cumsum(dim=1) * 0.01
        c_st = torch.randn(B, H, P, N_st, dtype=torch.float32, device=dev) * 0.25
        c_dec = torch.exp(-torch.rand(B, H, dtype=torch.float32, device=dev) * 0.5)

        y_ref, f_ref = ref_eager(y_loc, C_loc, dA_cs, c_st, c_dec)
        y_op, f_op = sp4_mamba2_state_pass(y_loc, C_loc, dA_cs, c_st, c_dec)
        torch.npu.synchronize()
        ok_loc = 1 if (torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4) and torch.allclose(f_op, f_ref, atol=1e-4, rtol=1e-4)) else 0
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

        t_op = bench(lambda: sp4_mamba2_state_pass(y_loc, C_loc, dA_cs, c_st, c_dec))
        t_eg = bench(lambda: ref_eager(y_loc, C_loc, dA_cs, c_st, c_dec))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(B, S, H, P, N_st, world)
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
