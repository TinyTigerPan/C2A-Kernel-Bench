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
    banned = {"contiguous", "cos", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "permute", "scaled_dot_product_attention", "sin", "transpose"}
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

def ref_eager(x_local, cos, sin, group=None):
    world = dist.get_world_size(group)
    B, S_loc, H_tot, D = x_local.shape
    H_loc = H_tot // world
    send_buf = x_local.view(B, S_loc, world, H_loc, D).permute(2, 0, 1, 3, 4).contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)
    y = recv_buf.permute(1, 0, 2, 3, 4).contiguous().view(B, world * S_loc, H_loc, D)
    yf = y.float()
    x0, x1 = yf[..., : D // 2], yf[..., D // 2 :]
    c = cos.view(1, world * S_loc, 1, D // 2)
    s = sin.view(1, world * S_loc, 1, D // 2)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat([y0, y1], dim=-1).to(torch.bfloat16)

def roofline_us(B, S_loc, H_tot, D, world=4):
    tensor_bytes = B * S_loc * H_tot * D * 2.0
    comm_bytes = (world - 1.0) / world * tensor_bytes
    hbm_bytes = 2.0 * tensor_bytes + world * S_loc * D * 4.0
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29689"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import ulysses_sp4_alltoall_qkv
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    # Edge cases: empty S_loc=0, S_loc=1, odd S_loc=17 with D=64
    for ename, B, S_loc, H_tot, D in [
        ("edge_s0", 2, 0, 32, 128),
        ("edge_s1", 1, 1, 16, 128),
        ("edge_s17_d64", 2, 17, 16, 64),
    ]:
        torch.manual_seed(600 + S_loc)
        ang = torch.randn(world * S_loc, D // 2, dtype=torch.float32, device=dev)
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        torch.manual_seed(6000 + S_loc * 10 + rank)
        x_local = torch.randn(B, S_loc, H_tot, D, dtype=torch.bfloat16, device=dev)
        try:
            y_op = ulysses_sp4_alltoall_qkv(x_local, cos, sin)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        if B > 0 and S_loc > 0:
            y_ref = ref_eager(x_local, cos, sin)
            ok_loc = 1 if (y_op.shape == y_ref.shape and torch.allclose(y_op.float(), y_ref.float(), atol=2e-2, rtol=2e-2)) else 0
        else:
            ok_loc = 1 if y_op.shape == (B, world * S_loc, H_tot // world, D) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("sp4_b2_sloc128_h32_d128",  2,  128, 32, 128),
        ("sp4_b2_sloc256_h32_d128",  2,  256, 32, 128),
        ("sp4_b2_sloc512_h32_d128",  2,  512, 32, 128),
        ("sp4_b1_sloc1024_h32_d128", 1, 1024, 32, 128),
        ("sp4_b4_sloc256_h16_d128",  4,  256, 16, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, S_loc, H_tot, D) in enumerate(cases):
        torch.manual_seed(7000 + idx)
        ang = torch.randn(world * S_loc, D // 2, dtype=torch.float32, device=dev)
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        torch.manual_seed(9000 + idx * 10 + rank)
        x_local = torch.randn(B, S_loc, H_tot, D, dtype=torch.bfloat16, device=dev)

        y_ref = ref_eager(x_local, cos, sin)
        y_op = ulysses_sp4_alltoall_qkv(x_local, cos, sin)
        torch.npu.synchronize()
        ok_loc = 1 if (y_op.shape == y_ref.shape and torch.allclose(y_op.float(), y_ref.float(), atol=2e-2, rtol=2e-2)) else 0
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

        t_op = bench(lambda: ulysses_sp4_alltoall_qkv(x_local, cos, sin))
        t_eg = bench(lambda: ref_eager(x_local, cos, sin))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(B, S_loc, H_tot, D, world)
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
