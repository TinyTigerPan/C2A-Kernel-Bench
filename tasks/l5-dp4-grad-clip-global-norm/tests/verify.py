import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12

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
    banned_calls = {
        "norm", "vector_norm", "matrix_norm", "linalg",
        "sqrt", "rsqrt", "isfinite", "isnan", "isinf", "nan_to_num",
        "clip_grad_norm_", "clip_grad_value_",
        "sum", "nansum", "pow", "square", "hypot",
        "dot", "vdot", "inner", "einsum", "tensordot",
        "AdamW", "_fused_adamw_",
        "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w",
        "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score",
        "npu_fused_infer_attention_score", "npu_grouped_matmul",
        "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k",
        "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul",
        "npu_swiglu", "scaled_dot_product_attention",
    }
    banned_attrs = {"linalg", "clip_grad_norm_", "clip_grad_value_"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            src = open(p).read()
            tree = ast.parse(src, filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if name in banned_calls:
                    return False, f"banned call {name}() in {rel}"
            elif isinstance(node, ast.Attribute):
                if node.attr in banned_attrs:
                    return False, f"banned attribute .{node.attr} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "linalg" in mod.split("."):
                    return False, f"banned import from {mod} in {rel}"
                for alias in node.names:
                    if alias.name in banned_calls or alias.name in banned_attrs:
                        return False, f"banned import {alias.name} in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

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

def check_outputs(out, grad_shard, grad_ref, r_clip, r_norm, r_inf, dev):
    if not (isinstance(out, tuple) and len(out) == 3):
        return False
    o_clip, o_norm, o_inf = out
    if not (isinstance(o_clip, torch.Tensor) and isinstance(o_norm, torch.Tensor) and isinstance(o_inf, torch.Tensor)):
        return False
    if not (o_clip.device == dev and o_norm.device == dev and o_inf.device == dev):
        return False
    if not (o_clip.shape == r_clip.shape and o_clip.dtype == torch.float32):
        return False
    if not (o_norm.shape == (1,) and o_norm.dtype == torch.float32):
        return False
    if not (o_inf.shape == (1,) and o_inf.dtype == torch.int32):
        return False
    N_sh = grad_shard.numel()
    if N_sh > 0:
        if o_clip.data_ptr() == grad_shard.data_ptr():
            return False
        if not torch.equal(grad_shard.view(torch.int32), grad_ref.view(torch.int32)):
            return False
    if not torch.equal(o_inf, r_inf):
        return False
    if r_inf.item() != 0:
        if not torch.isposinf(o_norm).all().item():
            return False
        if N_sh > 0 and not torch.equal(o_clip, torch.zeros_like(o_clip)):
            return False
    else:
        if not torch.isfinite(o_norm).all().item():
            return False
        if not torch.allclose(o_norm, r_norm, atol=1e-4, rtol=1e-4):
            return False
        if N_sh > 0:
            if not torch.isfinite(o_clip).all().item():
                return False
            rel_l2 = (o_clip - r_clip).norm().item() / (r_clip.norm().item() + 1e-8)
            if rel_l2 > 1e-3 or not torch.allclose(o_clip, r_clip, atol=1e-4, rtol=1e-4):
                return False
    return True

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29823"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import dp4_grad_clip_global_norm
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    edge_specs = [
        "edge_n0",
        "edge_n17_unaligned",
        "edge_no_clip",
        "edge_strong_clip",
        "edge_all_zeros",
        "edge_cross_rank_nan_inf",
        "edge_nan_only_tail",
        "edge_pos_inf_only",
        "edge_neg_inf_only",
        "edge_zero_maxnorm_eps",
        "edge_unequal_shards_n0",
    ]
    for eidx, ename in enumerate(edge_specs):
        torch.manual_seed(9400 + eidx * 100 + rank)
        max_norm, eps = 1.0, 1e-6
        if ename == "edge_n0":
            grad_shard = torch.empty((0,), dtype=torch.float32, device=dev)
        elif ename == "edge_n17_unaligned":
            grad_shard = torch.randn((17,), dtype=torch.float32, device=dev) * 0.5
        elif ename == "edge_no_clip":
            grad_shard = torch.randn((4096,), dtype=torch.float32, device=dev) * 1e-3
            max_norm = 10.0
        elif ename == "edge_strong_clip":
            grad_shard = torch.randn((4096,), dtype=torch.float32, device=dev) * 5.0
            max_norm = 0.5
        elif ename == "edge_all_zeros":
            grad_shard = torch.zeros((1024,), dtype=torch.float32, device=dev)
        elif ename == "edge_cross_rank_nan_inf":
            grad_shard = torch.randn((4113,), dtype=torch.float32, device=dev) * 0.25
            if rank == 2:
                grad_shard[13] = float("inf")
                grad_shard[4112] = float("-inf")
            elif rank == 3:
                grad_shard[2051] = float("nan")
        elif ename == "edge_nan_only_tail":
            grad_shard = torch.randn((2049,), dtype=torch.float32, device=dev) * 0.5
            if rank == 3:
                grad_shard[-1] = float("nan")
        elif ename == "edge_pos_inf_only":
            grad_shard = torch.randn((2049,), dtype=torch.float32, device=dev) * 0.5
            if rank == 1:
                grad_shard[0] = float("inf")
        elif ename == "edge_neg_inf_only":
            grad_shard = torch.randn((2049,), dtype=torch.float32, device=dev) * 0.5
            if rank == 2:
                grad_shard[2047] = float("-inf")
        elif ename == "edge_zero_maxnorm_eps":
            grad_shard = torch.randn((256,), dtype=torch.float32, device=dev) * 0.5
            max_norm, eps = 0.0, 0.0
        elif ename == "edge_unequal_shards_n0":
            if rank == 0:
                grad_shard = torch.empty((0,), dtype=torch.float32, device=dev)
            else:
                grad_shard = torch.randn((513,), dtype=torch.float32, device=dev) * 0.2

        grad_ref = grad_shard.clone()
        r_clip, r_norm, r_inf = ref_eager(grad_ref, max_norm=max_norm, eps=eps)
        try:
            out = dp4_grad_clip_global_norm(grad_shard, max_norm=max_norm, eps=eps)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return

        ok_loc = 1 if check_outputs(out, grad_shard, grad_ref, r_clip, r_norm, r_inf, dev) else 0
        if ename == "edge_no_clip" and ok_loc == 1:
            if not torch.allclose(out[0], grad_ref, atol=1e-6, rtol=1e-6):
                ok_loc = 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("fsdp_shard_256k", 262144),
        ("fsdp_shard_1m",   1048576),
        ("fsdp_shard_4m",   4194304),
        ("fsdp_shard_8m",   8388608),
        ("fsdp_shard_16m",  16777216),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N_sh) in enumerate(cases):
        torch.manual_seed(14200 + idx * 10 + rank)
        grad_shard = torch.randn(N_sh, dtype=torch.float32, device=dev) * 0.01
        grad_ref = grad_shard.clone()

        r_clip, r_norm, r_inf = ref_eager(grad_ref, max_norm=1.0, eps=1e-6)
        try:
            out = dp4_grad_clip_global_norm(grad_shard, max_norm=1.0, eps=1e-6)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "error": str(e)})
            dist.destroy_process_group()
            return

        ok_loc = 1 if check_outputs(out, grad_shard, grad_ref, r_clip, r_norm, r_inf, dev) else 0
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

        t_op = bench(lambda: dp4_grad_clip_global_norm(grad_shard, max_norm=1.0, eps=1e-6))
        t_eg = bench(lambda: ref_eager(grad_shard, max_norm=1.0, eps=1e-6))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(N_sh)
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
