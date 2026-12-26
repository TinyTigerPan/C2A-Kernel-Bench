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
    banned = {"addmm", "bmm", "einsum", "layer_norm", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_all_gather_base_mm", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_mm_all_reduce_add_rms_norm", "npu_mm_all_reduce_base", "npu_mm_reduce_scatter_base", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention"}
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

def ref_eager(x_local, w_local, res_shard, gamma, eps=1e-6, group=None):
    world = dist.get_world_size(group)
    partial = F.linear(x_local, w_local)
    scattered = torch.empty((x_local.size(0) // world, w_local.size(0)), dtype=x_local.dtype, device=x_local.device)
    dist.reduce_scatter_tensor(scattered, partial, group=group)
    upd_fp32 = scattered.float() + res_shard.float()
    upd = upd_fp32.to(torch.bfloat16)
    norm = (upd_fp32 * torch.rsqrt(upd_fp32.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()).to(torch.bfloat16)
    return norm, upd

def roofline_us(M, N, K_local, world=4):
    flops = 2.0 * M * N * K_local
    comm_bytes = (world - 1.0) / world * (M * N * 2.0)
    m_shard = M / world
    hbm_bytes = 2.0 * (M * K_local + N * K_local + m_shard * N + N + 2.0 * m_shard * N)
    return max(flops / CUBE_PEAK_FLOPS, comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29709"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import tp4_gemm_reducescatter_rms
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        dist.destroy_process_group()
        return

    for ename, M, N, K in [("edge_m0", 0, 7168, 2048), ("edge_m4", 4, 7168, 2048), ("edge_m20", 20, 5120, 1536)]:
        torch.manual_seed(500 + M)
        gamma = torch.randn(N, dtype=torch.bfloat16, device=dev)
        torch.manual_seed(5000 + M * 10 + rank)
        x_local = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.05
        w_local = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.1
        res_shard = torch.randn(M // world, N, dtype=torch.bfloat16, device=dev) * 0.5
        try:
            n_op, u_op = tp4_gemm_reducescatter_rms(x_local, w_local, res_shard, gamma)
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e)})
            dist.destroy_process_group()
            return
        if M > 0:
            n_ref, u_ref = ref_eager(x_local, w_local, res_shard, gamma)
            ok_loc = 1 if (torch.allclose(n_op.float(), n_ref.float(), atol=5e-2, rtol=5e-2) and
                           torch.allclose(u_op.float(), u_ref.float(), atol=5e-2, rtol=5e-2)) else 0
        else:
            ok_loc = 1 if (n_op.shape == (0, N) and u_op.shape == (0, N)) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("decode_16_n7168_k2048",    16,   7168, 2048),
        ("decode_128_n7168_k2048",   128,  7168, 2048),
        ("prefill_512_n7168_k2048",  512,  7168, 2048),
        ("prefill_2048_n7168_k2048", 2048, 7168, 2048),
        ("prefill_1024_n5120_k1536", 1024, 5120, 1536),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(4040 + idx)
        gamma = torch.randn(N, dtype=torch.bfloat16, device=dev)
        torch.manual_seed(9000 + idx * 10 + rank)
        x_local = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.05
        w_local = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.1
        res_shard = torch.randn(M // world, N, dtype=torch.bfloat16, device=dev) * 0.5

        n_ref, u_ref = ref_eager(x_local, w_local, res_shard, gamma)
        n_op, u_op = tp4_gemm_reducescatter_rms(x_local, w_local, res_shard, gamma)
        torch.npu.synchronize()
        ok_loc = 1 if (torch.allclose(n_op.float(), n_ref.float(), atol=5e-2, rtol=5e-2) and
                       torch.allclose(u_op.float(), u_ref.float(), atol=5e-2, rtol=5e-2)) else 0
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

        t_op = bench(lambda: tp4_gemm_reducescatter_rms(x_local, w_local, res_shard, gamma))
        t_eg = bench(lambda: ref_eager(x_local, w_local, res_shard, gamma))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(M, N, K, world)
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
