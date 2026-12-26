import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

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
    banned = {"argmax", "argsort", "cdist", "minimum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sort", "topk"}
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

def ref_eager(xyz, n_sample, radius, max_nbr):
    B, N, _ = xyz.shape
    dev = xyz.device
    centroids = torch.zeros((B, n_sample), dtype=torch.int32, device=dev)
    min_dist = torch.full((B, N), float("inf"), dtype=torch.float32, device=dev)
    batch_idx = torch.arange(B, device=dev)
    farthest = torch.zeros(B, dtype=torch.long, device=dev)
    for s in range(n_sample):
        centroids[:, s] = farthest.to(torch.int32)
        c_xyz = xyz[batch_idx, farthest, :].unsqueeze(1)
        d2 = ((xyz - c_xyz) ** 2).sum(dim=-1)
        min_dist = torch.minimum(min_dist, d2)
        if s + 1 < n_sample:
            farthest = torch.argmax(min_dist, dim=-1)
    c_coords = xyz.gather(1, centroids.long().unsqueeze(-1).expand(B, n_sample, 3))
    diff = xyz.unsqueeze(1) - c_coords.unsqueeze(2)
    d2_all = (diff * diff).sum(dim=-1)
    in_ball = d2_all < (radius * radius)
    j_idx = torch.arange(N, dtype=torch.int32, device=dev).view(1, 1, N).expand(B, n_sample, N)
    sentinel = torch.full_like(j_idx, N)
    masked = torch.where(in_ball, j_idx, sentinel)
    k_take = min(N, max_nbr)
    sorted_idx = masked.sort(dim=-1).values[:, :, :k_take]
    if k_take < max_nbr:
        pad = torch.full((B, n_sample, max_nbr - k_take), N, dtype=sorted_idx.dtype, device=dev)
        sorted_idx = torch.cat([sorted_idx, pad], dim=-1)
    first_idx = sorted_idx[:, :, :1].expand(B, n_sample, max_nbr)
    ball_idx = torch.where(sorted_idx < N, sorted_idx, first_idx).to(torch.int32)
    return centroids, ball_idx

def roofline_us(B, N, M, K):
    bytes_rw = (B * N * 3 + B * M + B * M * K) * 4.0
    flops = B * M * N * 13.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import pointnet_fps_ballquery
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: B=0, small N with ball padding, exact integer grid tie-breaking
    for ename, B, N, M, rad, K, is_grid in [
        ("edge_b0",             0, 128,  16, 0.3, 16, False),
        ("edge_n_lt_k",         2,   5,   3, 2.0, 16, False),
        ("edge_small_pad_n32",  2,  32,   8, 0.4, 16, False),
        ("edge_exact_tie_grid", 1,  64,  16, 1.5, 16, True),
    ]:
        torch.manual_seed(101 + N)
        if is_grid:
            g = torch.cartesian_prod(
                torch.arange(4, dtype=torch.float32),
                torch.arange(4, dtype=torch.float32),
                torch.arange(4, dtype=torch.float32),
            ).unsqueeze(0).to(dev)
            xyz = g.contiguous()
        else:
            xyz = (torch.randn(B, N, 3, dtype=torch.float32, device=dev) * 0.5).contiguous()
        got_c, got_b = pointnet_fps_ballquery(xyz, M, rad, K)
        torch.npu.synchronize()
        if (got_c.shape != (B, M) or got_b.shape != (B, M, K)
                or got_c.dtype != torch.int32 or got_b.dtype != torch.int32
                or got_c.device != xyz.device or got_b.device != xyz.device):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "detail": f"meta mismatch c=({got_c.shape},{got_c.dtype},{got_c.device}) b=({got_b.shape},{got_b.dtype},{got_b.device})",
            })
            return
        if B > 0:
            ref_c, ref_b = ref_eager(xyz, M, rad, K)
            if not (torch.equal(got_c, ref_c) and torch.equal(got_b, ref_b)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "c_mismatch": int((got_c != ref_c).sum().item()),
                    "b_mismatch": int((got_b != ref_b).sum().item()),
                })
                return

    cases = [
        ("pc_b4_n1024_s128_k16", 4, 1024, 128, 0.35, 16),
        ("pc_b8_n2048_s256_k32", 8, 2048, 256, 0.30, 32),
        ("pc_b4_n4096_s512_k32", 4, 4096, 512, 0.25, 32),
        ("pc_b8_n4096_s512_k32", 8, 4096, 512, 0.25, 32),
        ("pc_b4_n8192_s512_k32", 4, 8192, 512, 0.20, 32),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N, M, rad, K) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        xyz = (torch.randn(B, N, 3, dtype=torch.float32, device=dev) * 0.5).contiguous()
        ref_c, ref_b = ref_eager(xyz, M, rad, K)
        got_c, got_b = pointnet_fps_ballquery(xyz, M, rad, K)
        torch.npu.synchronize()
        if (got_c.shape != (B, M) or got_b.shape != (B, M, K)
                or got_c.dtype != torch.int32 or got_b.dtype != torch.int32
                or got_c.device != xyz.device or got_b.device != xyz.device
                or not (torch.equal(got_c, ref_c) and torch.equal(got_b, ref_b))):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "c_mismatch": int((got_c != ref_c).sum().item()),
                "b_mismatch": int((got_b != ref_b).sum().item()),
            })
            return
        t_op = bench_us(lambda: pointnet_fps_ballquery(xyz, M, rad, K), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(xyz, M, rad, K), warmup=2, iters=5)
        roof = roofline_us(B, N, M, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
        })

    gm = lambda xs: math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs))
    gm_sp, gm_hap, gm_op, gm_hr = round(gm(sps), 4), round(gm(haps), 2), round(gm(ops), 3), round(gm(hratios), 4)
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

if __name__ == "__main__":
    main()
