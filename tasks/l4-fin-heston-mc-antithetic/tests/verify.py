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
    banned = {"clamp", "exp", "log", "maximum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sqrt", "where"}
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

def make_heston_inputs(B, P_paths, N_steps, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    spot    = 80.0 + 40.0 * torch.rand((B,), generator=g)
    strike  = spot * (0.85 + 0.30 * torch.rand((B,), generator=g))
    barrier = spot * (1.25 + 0.55 * torch.rand((B,), generator=g))
    v0      = 0.02 + 0.06 * torch.rand((B,), generator=g)
    kappa   = 1.0 + 3.0 * torch.rand((B,), generator=g)
    theta   = 0.02 + 0.06 * torch.rand((B,), generator=g)
    xi      = 0.2 + 0.5 * torch.rand((B,), generator=g)
    rho     = -0.85 + 0.65 * torch.rand((B,), generator=g)
    r       = 0.01 + 0.05 * torch.rand((B,), generator=g)
    T       = 0.5 + 1.5 * torch.rand((B,), generator=g)
    z1 = torch.randn((P_paths, N_steps), generator=g, dtype=torch.float32)
    z2 = torch.randn((P_paths, N_steps), generator=g, dtype=torch.float32)
    return tuple(t.to(dev).contiguous() for t in (spot, strike, barrier, v0, kappa, theta, xi, rho, r, T, z1, z2))

def ref_eager(spot, strike, barrier, v0, kappa, theta, xi, rho, r, T, z1, z2):
    B = spot.shape[0]
    P_paths, N_steps = z1.shape
    dt = (T / float(N_steps)).unsqueeze(1)
    sqrt_dt = torch.sqrt(dt)
    s1r = torch.sqrt((1.0 - rho * rho).clamp(min=0.0)).unsqueeze(1)
    logS0 = torch.log(spot).unsqueeze(1)
    logB = torch.log(barrier).unsqueeze(1)
    disc = torch.exp(-r * T)
    kap = kappa.unsqueeze(1); th = theta.unsqueeze(1); xi_u = xi.unsqueeze(1)
    rho_u = rho.unsqueeze(1); r_u = r.unsqueeze(1); K_u = strike.unsqueeze(1)

    logS_p = logS0.expand(B, P_paths).clone()
    v_p = v0.unsqueeze(1).expand(B, P_paths).clone()
    maxS_p = logS_p.clone()
    logS_n = logS_p.clone(); v_n = v_p.clone(); maxS_n = logS_p.clone()

    for t in range(N_steps):
        g1 = z1[:, t].unsqueeze(0); g2 = z2[:, t].unsqueeze(0)
        dW1 = sqrt_dt * g1
        dW2 = sqrt_dt * (rho_u * g1 + s1r * g2)
        vp = v_p.clamp(min=0.0); svp = torch.sqrt(vp)
        v_p = v_p + kap * (th - vp) * dt + xi_u * svp * dW2
        logS_p = logS_p + (r_u - 0.5 * vp) * dt + svp * dW1
        maxS_p = torch.maximum(maxS_p, logS_p)
        vn = v_n.clamp(min=0.0); svn = torch.sqrt(vn)
        v_n = v_n + kap * (th - vn) * dt - xi_u * svn * dW2
        logS_n = logS_n + (r_u - 0.5 * vn) * dt - svn * dW1
        maxS_n = torch.maximum(maxS_n, logS_n)

    pay_p = torch.where(maxS_p < logB, (torch.exp(logS_p) - K_u).clamp(min=0.0), torch.zeros_like(logS_p))
    pay_n = torch.where(maxS_n < logB, (torch.exp(logS_n) - K_u).clamp(min=0.0), torch.zeros_like(logS_n))
    return disc * (pay_p + pay_n).sum(dim=1) / float(2 * P_paths)

def roofline_us(B, P_paths, N_steps):
    bytes_rw = (11 * B + 2 * P_paths * N_steps) * 4.0
    flops = B * P_paths * 2.0 * N_steps * 22.0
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
        from solution import heston_mc_antithetic
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, Pp, Ns in [
        ("edge_b4_p32_s16",  4, 32, 16),
        ("edge_b9_p137_s24", 9, 137, 24),
    ]:
        inp = list(make_heston_inputs(B, Pp, Ns, 101 + B + Pp, dev))
        # Make contract 0 already knocked out (barrier <= spot)
        inp[2] = inp[2].clone()
        inp[2][0] = inp[0][0] * 0.9
        ref = ref_eager(*inp)
        out = heston_mc_antithetic(*inp)
        torch.npu.synchronize()
        max_e = (out - ref).abs().max().item()
        mean_e = (out - ref).abs().mean().item()
        if not (torch.allclose(out, ref, atol=5e-2, rtol=5e-3) and mean_e < 2e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, "max_err": max_e, "mean_err": mean_e,
            })
            return

    cases = [
        ("heston_b64_p512_s64",    64,  512,  64),
        ("heston_b128_p1024_s64", 128, 1024,  64),
        ("heston_b256_p1024_s128",256, 1024, 128),
        ("heston_b256_p2048_s128",256, 2048, 128),
        ("heston_b512_p2048_s128",512, 2048, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, Pp, Ns) in enumerate(cases):
        inp = make_heston_inputs(B, Pp, Ns, 6066 + idx, dev)
        ref = ref_eager(*inp)
        out = heston_mc_antithetic(*inp)
        torch.npu.synchronize()
        max_e = (out - ref).abs().max().item()
        mean_e = (out - ref).abs().mean().item()
        if not (torch.allclose(out, ref, atol=5e-2, rtol=5e-3) and mean_e < 2e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, "max_err": max_e, "mean_err": mean_e,
            })
            return
        t_op = bench_us(lambda: heston_mc_antithetic(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=2, iters=6)
        roof = roofline_us(B, Pp, Ns)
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
