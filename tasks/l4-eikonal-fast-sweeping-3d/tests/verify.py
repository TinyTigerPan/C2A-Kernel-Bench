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
    banned = {"maximum", "minimum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pad", "scaled_dot_product_attention", "sqrt", "where"}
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

def ref_eikonal(T_init, slowness, n_iters):
    T = T_init.clone()
    NZ, NY, NX = T.shape
    dev = T.device
    zz, yy, xx = torch.meshgrid(
        torch.arange(NZ, device=dev),
        torch.arange(NY, device=dev),
        torch.arange(NX, device=dev),
        indexing="ij",
    )
    parity = (zz + yy + xx) & 1
    big = 1e30
    h = slowness
    for _ in range(n_iters):
        for color in (0, 1):
            tx_l = torch.cat([torch.full((NZ, NY, 1), big, device=dev), T[:, :, :-1]], dim=2)
            tx_r = torch.cat([T[:, :, 1:], torch.full((NZ, NY, 1), big, device=dev)], dim=2)
            tx = torch.minimum(tx_l, tx_r)

            ty_l = torch.cat([torch.full((NZ, 1, NX), big, device=dev), T[:, :-1, :]], dim=1)
            ty_r = torch.cat([T[:, 1:, :], torch.full((NZ, 1, NX), big, device=dev)], dim=1)
            ty = torch.minimum(ty_l, ty_r)

            tz_l = torch.cat([torch.full((1, NY, NX), big, device=dev), T[:-1, :, :]], dim=0)
            tz_r = torch.cat([T[1:, :, :], torch.full((1, NY, NX), big, device=dev)], dim=0)
            tz = torch.minimum(tz_l, tz_r)

            u = torch.minimum(tx, ty); v = torch.maximum(tx, ty)
            a = torch.minimum(u, tz); w = torch.maximum(u, tz)
            b = torch.minimum(v, w); c = torch.maximum(v, w)

            t1 = a + h
            dab = a - b; dbc = b - c; dac = a - c
            disc2 = (2.0 * h * h - dab * dab).clamp(min=0.0)
            t2 = 0.5 * (a + b + torch.sqrt(disc2))
            disc3 = (3.0 * h * h - (dab * dab + dbc * dbc + dac * dac)).clamp(min=0.0)
            t3 = (a + b + c + torch.sqrt(disc3)) / 3.0

            t_cand = torch.where(t1 <= b, t1, torch.where(t2 <= c, t2, t3))
            T = torch.where(parity == color, torch.minimum(T, t_cand), T)
    return T

def roofline_us(NZ, NY, NX, n_iters):
    V = NZ * NY * NX
    bytes_rw = V * 4 * (3.0 * 2.0 * n_iters)
    flops = V * (2.0 * n_iters) * 35.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_match(got, ref):
    if got.shape != ref.shape or got.dtype != torch.float32:
        return False, f"shape/dtype mismatch {got.shape}/{got.dtype}"
    if not torch.isfinite(got).all():
        return False, "non-finite output"
    err = (got - ref).abs().max().item()
    if err > 1e-4:
        return False, f"max_err={err:.3e}"
    return True, f"max_err={err:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import eikonal_redblack_3d
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: non-multiple-of-32 odd grid (11, 13, 15), corner source (0,0,0) and (NZ-1,NY-1,NX-1)
    torch.manual_seed(555)
    T_e = torch.full((11, 13, 15), 1e6, dtype=torch.float32, device=dev)
    T_e[0, 0, 0] = 0.0
    T_e[10, 12, 14] = 0.0
    sl_e = 0.2 + torch.rand((11, 13, 15), dtype=torch.float32, device=dev) * 2.0
    ref_e = ref_eikonal(T_e, sl_e, 6)
    got_e = eikonal_redblack_3d(T_e, sl_e, 6)
    torch.npu.synchronize()
    ok_e, msg_e = check_match(got_e, ref_e)
    if not ok_e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": msg_e})
        return

    cases = [
        ("eikonal_32x32x32_it8",   32, 32, 32,  8),
        ("eikonal_64x64x64_it8",   64, 64, 64,  8),
        ("eikonal_64x64x64_it16",  64, 64, 64, 16),
        ("eikonal_96x96x96_it8",   96, 96, 96,  8),
        ("eikonal_48x64x64_it12",  48, 64, 64, 12),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for i, (name, NZ, NY, NX, n_iters) in enumerate(cases):
        torch.manual_seed(4600 + i)
        T_init = torch.full((NZ, NY, NX), 1e6, dtype=torch.float32, device=dev)
        T_init[NZ // 2, NY // 2, NX // 2] = 0.0
        T_init[NZ // 4, NY // 4, NX // 4] = 0.0
        T_init[3 * NZ // 4, 3 * NY // 4, 3 * NX // 4] = 0.0
        slowness = 0.5 + torch.rand((NZ, NY, NX), dtype=torch.float32, device=dev) * 1.5

        ref = ref_eikonal(T_init, slowness, n_iters)
        got = eikonal_redblack_3d(T_init, slowness, n_iters)
        torch.npu.synchronize()
        ok, info = check_match(got, ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": info})
            return

        t_op = bench_us(lambda: eikonal_redblack_3d(T_init, slowness, n_iters), 3, 10)
        t_eg = bench_us(lambda: ref_eikonal(T_init, slowness, n_iters), 1, 3)
        roof = roofline_us(NZ, NY, NX, n_iters)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "quality": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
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
