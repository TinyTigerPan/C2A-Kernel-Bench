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
    banned = {"bmm", "cat", "conv3d", "einsum", "index_select", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pad", "roll", "scaled_dot_product_attention", "where"}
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

def ref_eager(Ex, Ey, Ez, Hx, Hy, Hz, ca_e, cb_e, da_h, db_h):
    def shift_p1(t, dim):
        idx = torch.arange(t.size(dim), device=t.device)
        idx = torch.clamp(idx + 1, max=t.size(dim) - 1)
        return t.index_select(dim, idx)
    def shift_m1(t, dim):
        idx = torch.arange(t.size(dim), device=t.device)
        idx = torch.clamp(idx - 1, min=0)
        return t.index_select(dim, idx)
    curl_ex = (shift_p1(Ez, 1) - Ez) - (shift_p1(Ey, 0) - Ey)
    curl_ey = (shift_p1(Ex, 0) - Ex) - (shift_p1(Ez, 2) - Ez)
    curl_ez = (shift_p1(Ey, 2) - Ey) - (shift_p1(Ex, 1) - Ex)
    Hx_n = da_h * Hx - db_h * curl_ex
    Hy_n = da_h * Hy - db_h * curl_ey
    Hz_n = da_h * Hz - db_h * curl_ez
    curl_hx = (Hz_n - shift_m1(Hz_n, 1)) - (Hy_n - shift_m1(Hy_n, 0))
    curl_hy = (Hx_n - shift_m1(Hx_n, 0)) - (Hz_n - shift_m1(Hz_n, 2))
    curl_hz = (Hy_n - shift_m1(Hy_n, 2)) - (Hx_n - shift_m1(Hx_n, 1))
    Ex_n = ca_e * Ex + cb_e * curl_hx
    Ey_n = ca_e * Ey + cb_e * curl_hy
    Ez_n = ca_e * Ez + cb_e * curl_hz
    return Ex_n, Ey_n, Ez_n, Hx_n, Hy_n, Hz_n

def make_fields(NZ, NY, NX, seed, dev, zero_bc=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mk = lambda: (torch.randn((NZ, NY, NX), generator=g) * 0.5).to(dev).contiguous()
    Ex, Ey, Ez, Hx, Hy, Hz = mk(), mk(), mk(), mk(), mk(), mk()
    zz, yy, xx = torch.meshgrid(torch.arange(NZ), torch.arange(NY), torch.arange(NX), indexing="ij")
    d_edge = torch.minimum(torch.minimum(zz, NZ - 1 - zz),
             torch.minimum(torch.minimum(yy, NY - 1 - yy), torch.minimum(xx, NX - 1 - xx))).float()
    pml = torch.clamp(1.0 - d_edge / 6.0, min=0.0) ** 2
    # 4 distinct bounded spatially varying material + absorbing-layer coefficient fields
    z_n = zz.float() / max(NZ - 1, 1)
    y_n = yy.float() / max(NY - 1, 1)
    x_n = xx.float() / max(NX - 1, 1)
    mat_e = torch.sin(math.pi * z_n) * torch.cos(math.pi * x_n)
    mat_h = torch.cos(math.pi * y_n) * torch.sin(math.pi * x_n)
    ca_e = (0.96 - 0.34 * pml + 0.03 * mat_e).clamp(0.10, 1.00).to(dev).contiguous()
    cb_e = (0.48 * (1.0 - 0.28 * pml) + 0.03 * mat_e).clamp(0.05, 0.90).to(dev).contiguous()
    da_h = (0.87 - 0.23 * pml + 0.03 * mat_h).clamp(0.10, 1.00).to(dev).contiguous()
    db_h = (0.36 * (1.0 - 0.19 * pml) + 0.03 * mat_h).clamp(0.05, 0.90).to(dev).contiguous()
    if zero_bc:
        for t in (ca_e, cb_e, da_h, db_h):
            t[0, :, :] = 0; t[-1, :, :] = 0
            t[:, 0, :] = 0; t[:, -1, :] = 0
            t[:, :, 0] = 0; t[:, :, -1] = 0
    return Ex, Ey, Ez, Hx, Hy, Hz, ca_e, cb_e, da_h, db_h

def check_outputs(out, refs):
    if not isinstance(out, (tuple, list)) or len(out) != len(refs):
        got_len = len(out) if isinstance(out, (tuple, list)) else type(out).__name__
        return False, {"error": f"expected {len(refs)}-tuple of tensors, got {got_len}"}
    max_diff = 0.0
    names = ("Ex_new", "Ey_new", "Ez_new", "Hx_new", "Hy_new", "Hz_new")
    for idx, (a, b) in enumerate(zip(out, refs)):
        nm = names[idx]
        if not isinstance(a, torch.Tensor):
            return False, {"error": f"{nm}: expected Tensor, got {type(a).__name__}"}
        if a.shape != b.shape:
            return False, {"error": f"{nm}: shape mismatch {tuple(a.shape)} != {tuple(b.shape)}"}
        if a.dtype != b.dtype:
            return False, {"error": f"{nm}: dtype mismatch {a.dtype} != {b.dtype}"}
        if a.device != b.device:
            return False, {"error": f"{nm}: device mismatch {a.device} != {b.device}"}
        if not torch.isfinite(a).all().item():
            return False, {"error": f"{nm}: non-finite values detected"}
        d = (a - b).abs().max().item() if a.numel() > 0 else 0.0
        if d > max_diff:
            max_diff = d
        if not torch.allclose(a, b, atol=1e-4, rtol=1e-4):
            return False, {"error": f"{nm}: accuracy mismatch", "diff": d}
    return True, {"diff": max_diff}

def roofline_us(NZ, NY, NX):
    cells = NZ * NY * NX
    bytes_rw = cells * 16.0 * 4.0
    flops = cells * 42.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=5, iters=15):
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
        from solution import fdtd_3d_maxwell_pml
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, NZ, NY, NX, zbc in [
        ("edge_4x4x4_pec", 4, 4, 4, True),
        ("edge_5x7x9_free", 5, 7, 9, False),
        ("edge_2x4x257_cross_tile", 2, 4, 257, False),
    ]:
        inp = make_fields(NZ, NY, NX, 101 + NZ + NX, dev, zero_bc=zbc)
        refs = ref_eager(*inp)
        ops = fdtd_3d_maxwell_pml(*inp)
        torch.npu.synchronize()
        ok, info = check_outputs(ops, refs)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, **info,
            })
            return

    cases = [
        ("fdtd_32x64x64", 32, 64, 64),
        ("fdtd_48x64x64", 48, 64, 64),
        ("fdtd_64x64x64", 64, 64, 64),
        ("fdtd_48x80x96", 48, 80, 96),
        ("fdtd_64x96x96", 64, 96, 96),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, NZ, NY, NX) in enumerate(cases):
        inp = make_fields(NZ, NY, NX, 4026 + idx, dev, zero_bc=True)
        refs = ref_eager(*inp)
        out = fdtd_3d_maxwell_pml(*inp)
        torch.npu.synchronize()
        ok, info = check_outputs(out, refs)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, **info,
            })
            return
        t_op = bench_us(lambda: fdtd_3d_maxwell_pml(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(NZ, NY, NX)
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
