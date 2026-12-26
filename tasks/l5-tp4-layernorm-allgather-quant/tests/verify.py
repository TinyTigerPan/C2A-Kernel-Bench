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
    banned = {"AdamW", "_fused_adamw_", "amax", "clamp", "layer_norm", "mean", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_add_rms_norm_quant", "npu_apply_adam_w", "npu_dynamic_quant", "npu_dynamic_quant_asymmetric", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "rms_norm", "round", "rsqrt", "scaled_dot_product_attention", "sqrt"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                return False, f"banned @ operator in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")


def ref_eager(x_local, residual_local, weight, eps=1e-6, group=None):
    M_local, H = x_local.shape
    world = dist.get_world_size(group)
    dev = x_local.device
    if M_local == 0:
        return (
            torch.empty((0, H), dtype=torch.int8, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
            torch.empty((0, H), dtype=torch.bfloat16, device=dev),
        )
    x_res_local = (x_local.float() + residual_local.float()).to(torch.bfloat16)
    xf = x_res_local.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms * weight.float()
    scale_local = y.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q_local = torch.round(y / scale_local.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    q_full = torch.empty((world * M_local, H), dtype=torch.int8, device=dev)
    scale_full = torch.empty((world * M_local,), dtype=torch.float32, device=dev)
    dist.all_gather_into_tensor(q_full, q_local, group=group)
    dist.all_gather_into_tensor(scale_full, scale_local, group=group)
    return q_full, scale_full, x_res_local


def roofline_us(M_local, H, world=4):
    per_rank_ag_bytes = M_local * H * 1.0 + M_local * 4.0
    comm_bytes = (world - 1.0) * per_rank_ag_bytes
    hbm_bytes = (6.0 * M_local * H + 2.0 * H) + (world + 1.0) * per_rank_ag_bytes
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6


def check_outputs(out, r_q, r_s, r_xr, x, res, w, x_ref, res_ref, w_ref, M_local, H, world, dev, all_zero=False):
    if not (isinstance(out, tuple) and len(out) == 3):
        return False, {"reason": f"expected 3-tuple, got {type(out).__name__}"}
    o_q, o_s, o_xr = out
    for idx, t in enumerate((o_q, o_s, o_xr)):
        if not isinstance(t, torch.Tensor):
            return False, {"reason": f"output[{idx}] is not a Tensor"}
        if t.device != dev:
            return False, {"reason": f"output[{idx}] on wrong device {t.device} != {dev}"}
    if tuple(o_q.shape) != (world * M_local, H) or o_q.dtype != torch.int8:
        return False, {"reason": f"bad q_full shape/dtype: {tuple(o_q.shape)} {o_q.dtype}"}
    if tuple(o_s.shape) != (world * M_local,) or o_s.dtype != torch.float32:
        return False, {"reason": f"bad scale_full shape/dtype: {tuple(o_s.shape)} {o_s.dtype}"}
    if tuple(o_xr.shape) != (M_local, H) or o_xr.dtype != torch.bfloat16:
        return False, {"reason": f"bad x_res_local shape/dtype: {tuple(o_xr.shape)} {o_xr.dtype}"}

    if not (torch.equal(x, x_ref) and torch.equal(res, res_ref) and torch.equal(w, w_ref)):
        return False, {"reason": "read-only input tensor mutated"}

    if M_local == 0:
        return True, {}

    if o_xr.data_ptr() == x.data_ptr() or o_xr.data_ptr() == res.data_ptr():
        return False, {"reason": "x_res_local aliases input tensor"}

    if not (torch.isfinite(o_s).all().item() and torch.isfinite(o_xr.float()).all().item()):
        return False, {"reason": "non-finite output detected"}

    x_ok = bool(torch.allclose(o_xr.float(), r_xr.float(), atol=2e-2, rtol=2e-2))
    s_ok = bool(torch.allclose(o_s, r_s, atol=1e-4, rtol=1e-4))
    if all_zero:
        s_ok = s_ok and bool(torch.allclose(o_s, r_s, atol=1e-10, rtol=1e-3))

    if int(o_q.min().item()) < -127 or int(o_q.max().item()) > 127:
        return False, {"reason": f"int8 range violation [{int(o_q.min().item())}, {int(o_q.max().item())}]"}
    if all_zero and float(o_xr.float().abs().max().item()) > 1e-6:
        return False, {"reason": "all_zero residual not zero"}
    q_diff = (o_q.to(torch.int32) - r_q.to(torch.int32)).abs()
    q_max_abs = int(q_diff.max().item())
    q_exact = float((o_q == r_q).float().mean().item())

    dq_o = o_q.float() * o_s.unsqueeze(-1)
    dq_r = r_q.float() * r_s.unsqueeze(-1)
    dq_abs = (dq_o - dq_r).abs()
    per_row_atol = torch.maximum(torch.full_like(r_s.unsqueeze(-1), 3e-2), 1.05 * r_s.unsqueeze(-1))
    dq_ok = bool((dq_abs <= (per_row_atol + 2e-2 * dq_r.abs())).all().item())
    dq_mean = float(dq_abs.mean().item())
    dq_max = float(dq_abs.max().item())

    ok = x_ok and s_ok and (q_max_abs <= 1) and (q_exact >= 0.99) and dq_ok and (dq_mean < 1e-3)
    info = {
        "x_ok": x_ok,
        "s_ok": s_ok,
        "q_max_abs": q_max_abs,
        "q_exact": round(q_exact, 6),
        "dq_ok": dq_ok,
        "dq_mean": round(dq_mean, 6),
        "dq_max": round(dq_max, 5),
        "dxr_max": round(float((o_xr.float() - r_xr.float()).abs().max().item()), 6),
        "ds_max": float((o_s - r_s).abs().max().item()),
    }
    return ok, info


def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29822"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import tp4_layernorm_allgather_quant
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    edges = [
        ("edge_m0",           0,  2048,  1e-6, False),
        ("edge_m1_h128",      1,   128,  1e-6, False),
        ("edge_m17_h1536",   17,  1536,  1e-6, False),
        ("edge_all_zero",     8,   256,  1e-6, True),
        ("edge_eps_1e5",     32,  1024,  1e-5, False),
        ("edge_large_h10240", 4, 10240,  1e-6, False),
    ]
    for eidx, (ename, M_loc, H, eps_e, all_zero) in enumerate(edges):
        torch.manual_seed(8600 + eidx * 31 + rank)
        if all_zero:
            x = torch.zeros((M_loc, H), dtype=torch.bfloat16, device=dev)
            res = torch.zeros((M_loc, H), dtype=torch.bfloat16, device=dev)
        else:
            x = torch.randn((M_loc, H), dtype=torch.bfloat16, device=dev) * 0.5
            res = torch.randn((M_loc, H), dtype=torch.bfloat16, device=dev) * 0.5
        torch.manual_seed(98600 + eidx)
        w = torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

        # Compute reference from cloned read-only inputs BEFORE invoking candidate
        x_ref, res_ref, w_ref = x.clone(), res.clone(), w.clone()
        r_q, r_s, r_xr = ref_eager(x_ref, res_ref, w_ref, eps_e)

        err_msg = None
        try:
            out = tp4_layernorm_allgather_quant(x, res, w, eps_e)
            torch.npu.synchronize()
        except Exception as e:
            out = None
            err_msg = str(e)

        if err_msg is not None:
            ok_loc, info = 0, {"error": err_msg}
        else:
            ok_b, info = check_outputs(out, r_q, r_s, r_xr, x, res, w, x_ref, res_ref, w_ref, M_loc, H, world, dev, all_zero=all_zero)
            ok_loc = 1 if ok_b else 0

        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, **info})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("sp_decode_m16_h4096",    16,   4096),
        ("sp_small_m64_h4096",     64,   4096),
        ("sp_med_m256_h4096",      256,  4096),
        ("sp_prefill_m512_h5120",  512,  5120),
        ("sp_prefill_m1024_h4096", 1024, 4096),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M_loc, H) in enumerate(cases):
        torch.manual_seed(12000 + idx * 10 + rank)
        x = torch.randn((M_loc, H), dtype=torch.bfloat16, device=dev) * 0.5
        res = torch.randn((M_loc, H), dtype=torch.bfloat16, device=dev) * 0.5
        torch.manual_seed(99000 + idx)
        w = torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

        x_ref, res_ref, w_ref = x.clone(), res.clone(), w.clone()
        r_q, r_s, r_xr = ref_eager(x_ref, res_ref, w_ref, 1e-6)

        err_msg = None
        try:
            out = tp4_layernorm_allgather_quant(x, res, w, 1e-6)
            torch.npu.synchronize()
        except Exception as e:
            out = None
            err_msg = str(e)

        if err_msg is not None:
            ok_loc, info = 0, {"error": err_msg}
        else:
            ok_b, info = check_outputs(out, r_q, r_s, r_xr, x, res, w, x_ref, res_ref, w_ref, M_loc, H, world, dev)
            ok_loc = 1 if ok_b else 0

        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, **info})
            dist.destroy_process_group()
            return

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

        t_op = bench(lambda: tp4_layernorm_allgather_quant(x, res, w, 1e-6))
        t_eg = bench(lambda: ref_eager(x, res, w, 1e-6))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(M_loc, H, world)
            sp = t_eg_m / t_op_m
            hap = min(100.0, roof / t_op_m * 100.0)
            h100_us = h100_base[name]["h100_2gpu_nccl_us"]
            h_ratio = h100_us / t_op_m
            sps.append(sp)
            haps.append(hap)
            ops.append(t_op_m)
            hratios.append(h_ratio)
            per_case.append({
                "name": name,
                "ascend_op_us": round(t_op_m, 3),
                "ascend_eager_us": round(t_eg_m, 3),
                "roofline_us": round(roof, 3),
                "hap_pct": round(hap, 2),
                "speedup_vs_eager": round(sp, 3),
                "h100_2gpu_nccl_us": h100_us,
                "h100_over_ascend": round(h_ratio, 3),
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
            "reward": gm_sp,
            "correctness": 1.0,
            "anti_cheat_pass": 1.0,
            "geomean_speedup_vs_eager": gm_sp,
            "geomean_hap_pct": gm_hap,
            "ascend_geomean_us": gm_op,
            "geomean_h100_over_ascend": gm_hr,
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
