import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F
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
    banned = {"conv3d", "correlate", "fft", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pad", "roll", "scaled_dot_product_attention", "unfold"}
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

def ref_exact_fp32(u_local, weights, group=None):
    NZ, NY, NX = u_local.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    dev = u_local.device
    halo_lo = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    halo_hi = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    if world > 1:
        prev_r = (rank - 1) % world
        next_r = (rank + 1) % world
        prev_g = prev_r if group is None else dist.get_global_rank(group, prev_r)
        next_g = next_r if group is None else dist.get_global_rank(group, next_r)
        send_top = u_local[0].contiguous()
        send_bot = u_local[NZ - 1].contiguous()
        ops = [
            dist.P2POp(dist.isend, send_top, prev_g, group=group),
            dist.P2POp(dist.irecv, halo_hi, next_g, group=group),
            dist.P2POp(dist.isend, send_bot, next_g, group=group),
            dist.P2POp(dist.irecv, halo_lo, prev_g, group=group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    else:
        halo_lo.copy_(u_local[NZ - 1])
        halo_hi.copy_(u_local[0])

    u_z = torch.cat([halo_lo.unsqueeze(0), u_local, halo_hi.unsqueeze(0)], dim=0)
    u_zy = torch.cat([u_z[:, -1:, :], u_z, u_z[:, :1, :]], dim=1)
    u_pad = torch.cat([u_zy[:, :, -1:], u_zy, u_zy[:, :, :1]], dim=2)
    w_cpu = weights.detach().cpu().tolist()
    out = torch.zeros_like(u_local)
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                out = out + w_cpu[dz][dy][dx] * u_pad[dz:dz + NZ, dy:dy + NY, dx:dx + NX]
    return out

def ref_eager(u_local, weights, group=None):
    NZ, NY, NX = u_local.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    dev = u_local.device
    halo_lo = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    halo_hi = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    if world > 1:
        prev_r = (rank - 1) % world
        next_r = (rank + 1) % world
        prev_g = prev_r if group is None else dist.get_global_rank(group, prev_r)
        next_g = next_r if group is None else dist.get_global_rank(group, next_r)
        send_top = u_local[0].contiguous()
        send_bot = u_local[NZ - 1].contiguous()
        ops = [
            dist.P2POp(dist.isend, send_top, prev_g, group=group),
            dist.P2POp(dist.irecv, halo_hi, next_g, group=group),
            dist.P2POp(dist.isend, send_bot, next_g, group=group),
            dist.P2POp(dist.irecv, halo_lo, prev_g, group=group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    else:
        halo_lo.copy_(u_local[NZ - 1])
        halo_hi.copy_(u_local[0])

    u_z = torch.cat([halo_lo.unsqueeze(0), u_local, halo_hi.unsqueeze(0)], dim=0)
    u_zy = torch.cat([u_z[:, -1:, :], u_z, u_z[:, :1, :]], dim=1)
    u_pad = torch.cat([u_zy[:, :, -1:], u_zy, u_zy[:, :, :1]], dim=2)
    return F.conv3d(u_pad.unsqueeze(0).unsqueeze(0), weights.view(1, 1, 3, 3, 3)).squeeze(0).squeeze(0)

def roofline_us(NZ, NY, NX):
    comm_bytes = 2.0 * (NY * NX * 4.0)
    hbm_bytes = (2.0 * NZ * NY * NX + 2.0 * NY * NX + 27.0) * 4.0
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29759"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import pp4_halo_3d_stencil_cfd
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    for ename, NZ, NY, NX in [("edge_z1", 1, 16, 16), ("edge_z2", 2, 16, 16), ("edge_odd", 5, 17, 23)]:
        torch.manual_seed(8400 + NZ * 10 + rank)
        u_loc = torch.randn(NZ, NY, NX, dtype=torch.float32, device=dev) * 0.5
        torch.manual_seed(8499 + NZ)
        w = torch.randn(3, 3, 3, dtype=torch.float32, device=dev) * 0.05
        w[1, 1, 1] += 0.5
        try:
            y_op = pp4_halo_3d_stencil_cfd(u_loc, w)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        y_ref = ref_exact_fp32(u_loc, w)
        ok_loc = 1 if torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("cfd_16x64x64",   16, 64, 64),
        ("cfd_16x128x128", 16, 128, 128),
        ("cfd_24x96x96",   24, 96, 96),
        ("cfd_32x64x128",  32, 64, 128),
        ("cfd_32x128x128", 32, 128, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, NZ, NY, NX) in enumerate(cases):
        torch.manual_seed(11000 + idx * 10 + rank)
        u_loc = torch.randn(NZ, NY, NX, dtype=torch.float32, device=dev) * 0.5
        torch.manual_seed(11099 + idx)
        w = torch.randn(3, 3, 3, dtype=torch.float32, device=dev) * 0.05
        w[1, 1, 1] += 0.5

        y_ref = ref_exact_fp32(u_loc, w)
        y_op = pp4_halo_3d_stencil_cfd(u_loc, w)
        torch.npu.synchronize()
        ok_loc = 1 if torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4) else 0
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

        t_op = bench(lambda: pp4_halo_3d_stencil_cfd(u_loc, w))
        t_eg = bench(lambda: ref_eager(u_loc, w))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(NZ, NY, NX)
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
