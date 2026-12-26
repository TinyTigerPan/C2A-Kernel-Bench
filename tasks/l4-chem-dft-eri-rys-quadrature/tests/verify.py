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
    banned = {"bmm", "einsum", "exp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rsqrt", "scaled_dot_product_attention", "sqrt"}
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

GL6_X2_LIST = [
    0.00114009162798957, 0.02869476995464123, 0.14492518595015338,
    0.38354437203335034, 0.68990415642090575, 0.93360960583114161,
]
GL6_W_LIST = [
    0.08566224618958518, 0.18038078652406936, 0.23395696728634555,
    0.23395696728634555, 0.18038078652406936, 0.08566224618958518,
]
TWO_PI_5_2 = 2.0 * (math.pi ** 2.5)

def make_eri_inputs(N_sh, Q, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    sh_centers = (torch.randn((N_sh, 3), generator=g) * 1.2).to(dev).contiguous()
    sh_alpha = (torch.rand((N_sh,), generator=g) * 1.8 + 0.3).to(dev).contiguous()
    sh_coeff = (torch.randn((N_sh,), generator=g) * 0.5 + 0.8).to(dev).contiguous()
    quartets = torch.randint(0, max(N_sh, 1), (Q, 4), generator=g, dtype=torch.int32).to(dev).contiguous()
    return sh_centers, sh_alpha, sh_coeff, quartets

def ref_eager(sh_centers, sh_alpha, sh_coeff, quartets):
    Q = quartets.shape[0]
    if Q == 0:
        return torch.empty((0, 3, 3), dtype=torch.float32, device=sh_centers.device)
    si, sj, sk, sl = quartets[:, 0].long(), quartets[:, 1].long(), quartets[:, 2].long(), quartets[:, 3].long()
    A, B, C, D = sh_centers[si], sh_centers[sj], sh_centers[sk], sh_centers[sl]
    al, be, ga, de = sh_alpha[si], sh_alpha[sj], sh_alpha[sk], sh_alpha[sl]
    ci, cj, ck, cl = sh_coeff[si], sh_coeff[sj], sh_coeff[sk], sh_coeff[sl]
    p = al + be; inv_p = 1.0 / p; mu_ab = al * be * inv_p
    P = (al.unsqueeze(-1) * A + be.unsqueeze(-1) * B) * inv_p.unsqueeze(-1)
    rab2 = ((A - B) ** 2).sum(dim=-1)
    q = ga + de; inv_q = 1.0 / q; mu_cd = ga * de * inv_q
    Qc = (ga.unsqueeze(-1) * C + de.unsqueeze(-1) * D) * inv_q.unsqueeze(-1)
    rcd2 = ((C - D) ** 2).sum(dim=-1)
    pq_sum = p + q; inv_pq_sum = 1.0 / pq_sum; rho = p * q * inv_pq_sum
    PQ = P - Qc
    T = rho * (PQ ** 2).sum(dim=-1)
    pref = ci * cj * ck * cl * TWO_PI_5_2 * inv_p * inv_q * torch.rsqrt(pq_sum) * torch.exp(-(mu_ab * rab2 + mu_cd * rcd2))
    x2 = torch.tensor(GL6_X2_LIST, dtype=torch.float32, device=sh_centers.device).view(1, 6)
    wg = torch.tensor(GL6_W_LIST, dtype=torch.float32, device=sh_centers.device).view(1, 6)
    e = wg * torch.exp(-T.unsqueeze(-1) * x2)
    f0 = e.sum(dim=-1) * pref
    f1 = (e * x2).sum(dim=-1) * pref
    f2 = (e * x2 * x2).sum(dim=-1) * pref
    PA = P - A
    QC = Qc - C
    WP = (-q * inv_pq_sum).unsqueeze(-1) * PQ
    WQ = (p * inv_pq_sum).unsqueeze(-1) * PQ
    psss0 = PA * f0.unsqueeze(-1) + WP * f1.unsqueeze(-1)
    psss1 = PA * f1.unsqueeze(-1) + WP * f2.unsqueeze(-1)
    out = psss0.unsqueeze(-1) * QC.unsqueeze(1) + psss1.unsqueeze(-1) * WQ.unsqueeze(1)
    eye = torch.eye(3, dtype=torch.float32, device=sh_centers.device).unsqueeze(0)
    out = out + eye * (0.5 * inv_pq_sum * f1).view(-1, 1, 1)
    return out

def roofline_us(N_sh, Q):
    bytes_rw = (Q * 4 + Q * 9 + N_sh * 5) * 4.0
    flops = Q * 155.0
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
        from solution import dft_eri_rys_quadrature
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Analytical T=0 moment check: F1(T=0) == 1/3 => coincident shells at origin yield eye(3) * (TWO_PI_5_2 / 192.0)
    assert abs(sum(w * x2 for w, x2 in zip(GL6_W_LIST, GL6_X2_LIST)) - 1.0 / 3.0) < 1e-12
    c0 = torch.zeros((1, 3), dtype=torch.float32, device=dev)
    a0 = torch.ones((1,), dtype=torch.float32, device=dev)
    k0 = torch.ones((1,), dtype=torch.float32, device=dev)
    q0 = torch.zeros((1, 4), dtype=torch.int32, device=dev)
    y0_op = dft_eri_rys_quadrature(c0, a0, k0, q0)
    torch.npu.synchronize()
    y0_exact = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0) * (TWO_PI_5_2 / 192.0)
    if (not isinstance(y0_op, torch.Tensor) or tuple(y0_op.shape) != (1, 3, 3)
            or y0_op.dtype != torch.float32 or y0_op.device != dev
            or not torch.isfinite(y0_op).all().item()
            or not torch.allclose(y0_op, y0_exact, atol=1e-5, rtol=1e-5)):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_analytical_t0_f1_one_third",
            "diff": (y0_op - y0_exact).abs().max().item() if isinstance(y0_op, torch.Tensor) and tuple(y0_op.shape) == (1, 3, 3) else -1.0,
        })
        return

    for ename, N_sh, Q in [
        ("edge_q0", 16, 0),
        ("edge_q1", 16, 1),
        ("edge_q17", 32, 17),
        ("edge_q257", 64, 257),
    ]:
        inps = make_eri_inputs(N_sh, Q, 101 + Q, dev)
        y_op = dft_eri_rys_quadrature(*inps)
        torch.npu.synchronize()
        if (not isinstance(y_op, torch.Tensor) or tuple(y_op.shape) != (Q, 3, 3)
                or y_op.dtype != torch.float32 or y_op.device != dev):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": "metadata mismatch"})
            return
        if Q > 0:
            y_ref = ref_eager(*inps)
            if not torch.isfinite(y_op).all().item() or not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "diff": (y_op - y_ref).abs().max().item(),
                })
                return

    cases = [
        ("eri_psps_q16k",   512,  16384),
        ("eri_psps_q64k",  1024,  65536),
        ("eri_psps_q131k", 1024, 131072),
        ("eri_psps_q262k", 2048, 262144),
        ("eri_psps_q524k", 2048, 524288),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N_sh, Q) in enumerate(cases):
        inps = make_eri_inputs(N_sh, Q, 2126 + idx, dev)
        y_ref = ref_eager(*inps)
        y_op = dft_eri_rys_quadrature(*inps)
        torch.npu.synchronize()
        if (not isinstance(y_op, torch.Tensor) or tuple(y_op.shape) != (Q, 3, 3)
                or y_op.dtype != torch.float32 or y_op.device != dev
                or not torch.isfinite(y_op).all().item()
                or not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (y_op - y_ref).abs().max().item() if isinstance(y_op, torch.Tensor) and tuple(y_op.shape) == (Q, 3, 3) else -1.0,
            })
            return
        t_op = bench_us(lambda: dft_eri_rys_quadrature(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(N_sh, Q)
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
