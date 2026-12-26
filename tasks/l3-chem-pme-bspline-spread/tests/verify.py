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
    banned = {"bincount", "index_add", "index_add_", "index_put", "index_put_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter_add", "scatter_add_"}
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

def make_pme(M, Ng, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    coords = torch.rand((M, 3), generator=g, dtype=torch.float32) * float(Ng)
    charges = torch.randn((M,), generator=g, dtype=torch.float32) * 0.5
    return coords.to(dev).contiguous(), charges.to(dev).contiguous()

def ref_eager(coords, charges, grid_size=32):
    M = coords.shape[0]
    Ng = int(grid_size)
    grid = torch.zeros((Ng * Ng * Ng,), dtype=torch.float32, device=coords.device)
    if M == 0:
        return grid.view(Ng, Ng, Ng)
    fl = torch.floor(coords)
    u = coords - fl
    i0 = fl.long().remainder(Ng)
    u2 = u * u
    u3 = u2 * u
    om = 1.0 - u
    inv6 = 1.0 / 6.0
    w = torch.stack([
        (om * om * om) * inv6,
        (3.0 * u3 - 6.0 * u2 + 4.0) * inv6,
        (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) * inv6,
        u3 * inv6,
    ], dim=-1)
    offs = torch.arange(4, device=coords.device, dtype=torch.long)
    ix = (i0[:, 0:1] + offs.unsqueeze(0)).remainder(Ng)
    iy = (i0[:, 1:2] + offs.unsqueeze(0)).remainder(Ng)
    iz = (i0[:, 2:3] + offs.unsqueeze(0)).remainder(Ng)
    w3d = (charges.view(M, 1, 1, 1) * w[:, 0, :].view(M, 4, 1, 1) * w[:, 1, :].view(M, 1, 4, 1) * w[:, 2, :].view(M, 1, 1, 4)).reshape(-1)
    idx = (ix.view(M, 4, 1, 1) * (Ng * Ng) + iy.view(M, 1, 4, 1) * Ng + iz.view(M, 1, 1, 4)).reshape(-1)
    grid.scatter_add_(0, idx, w3d)
    return grid.view(Ng, Ng, Ng)

def roofline_us(M, Ng):
    bytes_rw = (M * 4.0 + Ng * Ng * Ng) * 4.0
    flops = M * 240.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=15):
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
        from solution import pme_bspline_spread
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: M=0
    g0 = pme_bspline_spread(
        torch.empty((0, 3), dtype=torch.float32, device=dev),
        torch.empty((0,), dtype=torch.float32, device=dev),
        16,
    )
    torch.npu.synchronize()
    if tuple(g0.shape) != (16, 16, 16) or g0.abs().max().item() != 0.0:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "edge_m0"})
        return

    # Edge 2: single atom + wrap-around boundary
    c_wrap = torch.tensor([[15.9, 15.8, 15.7], [0.05, 0.02, 15.99]], dtype=torch.float32, device=dev)
    q_wrap = torch.tensor([1.5, -0.75], dtype=torch.float32, device=dev)
    for ename, c, q, Ng in [("edge_wrap", c_wrap, q_wrap, 16), ("edge_m37_g16", *make_pme(37, 16, 777, dev), 16)]:
        ref = ref_eager(c, q, Ng)
        op = pme_bspline_spread(c, q, Ng)
        torch.npu.synchronize()
        if not torch.allclose(op, ref, atol=2e-3, rtol=2e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, "max_err": (op - ref).abs().max().item()
            })
            return

    cases = [
        ("pme_water_8k_g32",     8192, 32),
        ("pme_prot_32k_g32",    32768, 32),
        ("pme_solv_32k_g64",    32768, 64),
        ("pme_prot_64k_g48",    65536, 48),
        ("pme_large_131k_g64", 131072, 64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, Ng) in enumerate(cases):
        c, q = make_pme(M, Ng, 2026 + idx, dev)
        ref = ref_eager(c, q, Ng)
        op = pme_bspline_spread(c, q, Ng)
        torch.npu.synchronize()
        if not torch.allclose(op, ref, atol=2e-3, rtol=2e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, "max_err": (op - ref).abs().max().item()
            })
            return
        t_op = bench_us(lambda: pme_bspline_spread(c, q, Ng), warmup=4, iters=15)
        t_eg = bench_us(lambda: ref_eager(c, q, Ng), warmup=3, iters=10)
        roof = roofline_us(M, Ng)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(hr, 3),
        })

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

if __name__ == "__main__":
    main()
