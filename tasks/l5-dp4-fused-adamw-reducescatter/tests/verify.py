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
    banned = {"AdamW", "_fused_adamw_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "rsqrt", "scaled_dot_product_attention", "sqrt"}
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

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29769"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import dp4_fused_adamw_reducescatter
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    for ename, N_tot, step, lr_e, wd_e in [("edge_n0", 0, 1, 1e-3, 0.01), ("edge_n64", 64, 1, 1e-3, 0.01), ("edge_n4128", 4128, 7, 1e-3, 0.01), ("edge_high_lr_wd", 1024, 1, 5e-2, 0.2)]:
        N_sh = N_tot // world
        torch.manual_seed(8500 + N_tot + rank)
        if ename == "edge_high_lr_wd":
            # Exact power-of-two BF16 gradients (+/-0.5) so 4-rank sum is exact and decay + v update are strongly tested
            g_full = (torch.randint(0, 2, (N_tot,), device=dev, dtype=torch.float32) * 1.0 - 0.5).to(torch.bfloat16)
            p_sh = torch.randn(N_sh, dtype=torch.float32, device=dev) * 2.0
            m_sh = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.1
            v_sh = torch.rand(N_sh, dtype=torch.float32, device=dev) * 0.05 + 1e-4
        else:
            g_full = torch.randn(N_tot, dtype=torch.bfloat16, device=dev) * 0.1
            p_sh = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.5
            m_sh = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.01
            v_sh = torch.rand(N_sh, dtype=torch.float32, device=dev) * 0.01 + 1e-5
        g_ref, p_ref_in, m_ref_in, v_ref_in = g_full.clone(), p_sh.clone(), m_sh.clone(), v_sh.clone()
        r_bf16, r_p, r_m, r_v = ref_eager(g_ref, p_ref_in, m_ref_in, v_ref_in, lr_e, 0.9, 0.999, 1e-8, wd_e, step)
        try:
            o_bf16, o_p, o_m, o_v = dp4_fused_adamw_reducescatter(g_full, p_sh, m_sh, v_sh, lr_e, 0.9, 0.999, 1e-8, wd_e, step)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        if N_tot > 0:
            inputs_unchanged = (
                torch.equal(g_full, g_ref) and torch.equal(p_sh, p_ref_in)
                and torch.equal(m_sh, m_ref_in) and torch.equal(v_sh, v_ref_in)
            )
            disjoint = (o_p.data_ptr() != p_sh.data_ptr() and o_m.data_ptr() != m_sh.data_ptr() and o_v.data_ptr() != v_sh.data_ptr())
            ok_loc = 1 if (
                inputs_unchanged and disjoint
                and o_bf16.shape == r_bf16.shape and o_bf16.dtype == torch.bfloat16
                and o_p.shape == r_p.shape and o_p.dtype == torch.float32
                and o_m.shape == r_m.shape and o_m.dtype == torch.float32
                and o_v.shape == r_v.shape and o_v.dtype == torch.float32
                and torch.isfinite(o_bf16).all().item() and torch.isfinite(o_p).all().item()
                and torch.isfinite(o_m).all().item() and torch.isfinite(o_v).all().item()
                and torch.allclose(o_bf16.float(), r_bf16.float(), atol=2e-2, rtol=2e-2)
                and torch.allclose(o_p, r_p, atol=5e-4, rtol=5e-4)
                and torch.allclose(o_m, r_m, atol=5e-4, rtol=5e-4)
                and torch.allclose(o_v, r_v, atol=5e-4, rtol=5e-4)
            ) else 0
        else:
            ok_loc = 1 if (o_bf16.numel() == 0 and o_p.numel() == 0 and o_m.numel() == 0 and o_v.numel() == 0) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("fsdp_1m",  1048576),
        ("fsdp_2m",  2097152),
        ("fsdp_4m",  4194304),
        ("fsdp_8m",  8388608),
        ("fsdp_16m", 16777216),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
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
        ok_loc = 1 if (
            torch.allclose(o_bf16.float(), r_bf16.float(), atol=2e-2, rtol=2e-2)
            and torch.allclose(o_p, r_p, atol=5e-4, rtol=5e-4)
            and torch.allclose(o_m, r_m, atol=5e-4, rtol=5e-4)
            and torch.allclose(o_v, r_v, atol=5e-4, rtol=5e-4)
        ) else 0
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

        t_op = bench(lambda: dp4_fused_adamw_reducescatter(g_full, p_sh, m_sh, v_sh, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10))
        t_eg = bench(lambda: ref_eager(g_full, p_sh, m_sh, v_sh, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(N_tot, world)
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
