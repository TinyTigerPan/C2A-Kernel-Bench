import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

CX  = [0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0]
CY  = [0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1]
CZ  = [0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1]
OPP = [0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17]
WQ  = [1.0/3.0] + [1.0/18.0]*6 + [1.0/36.0]*12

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
    banned = {"bmm", "conv3d", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "roll", "scaled_dot_product_attention", "where"}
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

def ref_eager(f_in, solid, omega=1.25):
    dev = f_in.device
    solid_b = solid != 0
    f_loc = torch.empty_like(f_in)
    for q in range(19):
        shifts = (CZ[q], CY[q], CX[q])
        pulled = torch.roll(f_in[..., q], shifts=shifts, dims=(0, 1, 2))
        nbr_solid = torch.roll(solid_b, shifts=shifts, dims=(0, 1, 2))
        f_loc[..., q] = torch.where(nbr_solid, f_in[..., OPP[q]], pulled)
    rho = f_loc.sum(dim=-1)
    cx_t = torch.tensor(CX, dtype=torch.float32, device=dev)
    cy_t = torch.tensor(CY, dtype=torch.float32, device=dev)
    cz_t = torch.tensor(CZ, dtype=torch.float32, device=dev)
    wq_t = torch.tensor(WQ, dtype=torch.float32, device=dev)
    rho_safe = torch.where(solid_b, torch.ones_like(rho), rho)
    ux = (f_loc * cx_t).sum(dim=-1) / rho_safe
    uy = (f_loc * cy_t).sum(dim=-1) / rho_safe
    uz = (f_loc * cz_t).sum(dim=-1) / rho_safe
    u2 = ux*ux + uy*uy + uz*uz
    eu = ux.unsqueeze(-1)*cx_t + uy.unsqueeze(-1)*cy_t + uz.unsqueeze(-1)*cz_t
    feq = wq_t * rho_safe.unsqueeze(-1) * (1.0 + 3.0*eu + 4.5*eu*eu - 1.5*u2.unsqueeze(-1))
    f_out = (1.0 - omega) * f_loc + omega * feq
    f_out = torch.where(solid_b.unsqueeze(-1), f_in, f_out)
    rho_out = torch.where(solid_b, torch.zeros_like(rho), rho)
    vel_out = torch.stack([ux, uy, uz], dim=-1)
    vel_out = torch.where(solid_b.unsqueeze(-1), torch.zeros_like(vel_out), vel_out)
    return f_out, rho_out, vel_out

def make_lbm_state(NZ, NY, NX, seed, dev, obstacle=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    rho0 = 1.0 + (torch.rand((NZ, NY, NX), generator=g) - 0.5) * 0.08
    u0 = (torch.rand((NZ, NY, NX, 3), generator=g) - 0.5) * 0.1
    cx_t = torch.tensor(CX, dtype=torch.float32)
    cy_t = torch.tensor(CY, dtype=torch.float32)
    cz_t = torch.tensor(CZ, dtype=torch.float32)
    wq_t = torch.tensor(WQ, dtype=torch.float32)
    u2 = (u0 * u0).sum(dim=-1, keepdim=True)
    eu = u0[..., 0:1]*cx_t + u0[..., 1:2]*cy_t + u0[..., 2:3]*cz_t
    f_in = wq_t * rho0.unsqueeze(-1) * (1.0 + 3.0*eu + 4.5*eu*eu - 1.5*u2)
    f_in = (f_in + (torch.rand_like(f_in) - 0.5) * 1e-3).clamp(min=1e-4)
    if obstacle:
        zz, yy, xx = torch.meshgrid(torch.arange(NZ), torch.arange(NY), torch.arange(NX), indexing="ij")
        r_sph = min(NZ, NY, NX) * 0.22
        solid = (((zz - NZ/2.0)**2 + (yy - NY/2.0)**2 + (xx - NX/2.0)**2) <= r_sph**2).to(torch.uint8)
    else:
        solid = torch.zeros((NZ, NY, NX), dtype=torch.uint8)
    return f_in.to(dev).contiguous(), solid.to(dev).contiguous()

def roofline_us(NZ, NY, NX):
    cells = NZ * NY * NX
    bytes_rw = cells * (19 * 4 + 1 + 19 * 4 + 4 * 4)
    flops = cells * 210.0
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
        from solution import lbm_d3q19_collide_stream
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, NZ, NY, NX, om, obs in [
        ("edge_4x4x4_free", 4, 4, 4, 1.2, False),
        ("edge_5x7x9_obs",  5, 7, 9, 1.5, True),
    ]:
        f_in, solid = make_lbm_state(NZ, NY, NX, 101 + NZ + NX, dev, obstacle=obs)
        fr, rr, vr = ref_eager(f_in, solid, om)
        fo, ro, vo = lbm_d3q19_collide_stream(f_in, solid, om)
        torch.npu.synchronize()
        if not (torch.allclose(fo, fr, atol=1e-4, rtol=1e-4)
                and torch.allclose(ro, rr, atol=1e-4, rtol=1e-4)
                and torch.allclose(vo, vr, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "df": (fo - fr).abs().max().item(), "dr": (ro - rr).abs().max().item(), "dv": (vo - vr).abs().max().item(),
            })
            return

    cases = [
        ("lbm_32x32x32",  32, 32,  32, 1.25),
        ("lbm_48x48x48",  48, 48,  48, 1.40),
        ("lbm_64x64x64",  64, 64,  64, 1.50),
        ("lbm_32x64x128", 32, 64, 128, 1.35),
        ("lbm_80x80x80",  80, 80,  80, 1.60),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, NZ, NY, NX, om) in enumerate(cases):
        f_in, solid = make_lbm_state(NZ, NY, NX, 2026 + idx, dev, obstacle=True)
        fr, rr, vr = ref_eager(f_in, solid, om)
        fo, ro, vo = lbm_d3q19_collide_stream(f_in, solid, om)
        torch.npu.synchronize()
        if not (torch.allclose(fo, fr, atol=1e-4, rtol=1e-4)
                and torch.allclose(ro, rr, atol=1e-4, rtol=1e-4)
                and torch.allclose(vo, vr, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "df": (fo - fr).abs().max().item(), "dr": (ro - rr).abs().max().item(), "dv": (vo - vr).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: lbm_d3q19_collide_stream(f_in, solid, om))
        t_eg = bench_us(lambda: ref_eager(f_in, solid, om), warmup=3, iters=10)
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
