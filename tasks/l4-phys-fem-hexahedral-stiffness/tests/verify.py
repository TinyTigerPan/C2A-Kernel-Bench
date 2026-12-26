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
    banned = {"addmm", "bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "tensordot"}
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

def make_fem_inputs(E, P, Q, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    u_elem = torch.randn((E, P, P, P), generator=g, dtype=torch.float32) * 0.5
    B_1d = torch.randn((Q, P), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(P))
    D_1d = torch.randn((Q, P), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(P))
    q_data = torch.empty((E, Q, Q, Q, 6), dtype=torch.float32)
    q_data[..., 0] = 1.0 + 0.3 * torch.rand((E, Q, Q, Q), generator=g)
    q_data[..., 3] = 1.0 + 0.3 * torch.rand((E, Q, Q, Q), generator=g)
    q_data[..., 5] = 1.0 + 0.3 * torch.rand((E, Q, Q, Q), generator=g)
    q_data[..., 1] = 0.15 * (torch.rand((E, Q, Q, Q), generator=g) - 0.5)
    q_data[..., 2] = 0.15 * (torch.rand((E, Q, Q, Q), generator=g) - 0.5)
    q_data[..., 4] = 0.15 * (torch.rand((E, Q, Q, Q), generator=g) - 0.5)
    return u_elem.to(dev).contiguous(), B_1d.to(dev).contiguous(), D_1d.to(dev).contiguous(), q_data.to(dev).contiguous()

def ref_eager(u_elem, B_1d, D_1d, q_data):
    uB = torch.einsum("eabc,kc->eabk", u_elem, B_1d)
    uD = torch.einsum("eabc,kc->eabk", u_elem, D_1d)
    uBB = torch.einsum("eabk,jb->eajk", uB, B_1d)
    uDB = torch.einsum("eabk,jb->eajk", uB, D_1d)
    uBD = torch.einsum("eabk,jb->eajk", uD, B_1d)
    du_dr = torch.einsum("eajk,ia->eijk", uBB, D_1d)
    du_ds = torch.einsum("eajk,ia->eijk", uDB, B_1d)
    du_dt = torch.einsum("eajk,ia->eijk", uBD, B_1d)
    f_r = q_data[..., 0] * du_dr + q_data[..., 1] * du_ds + q_data[..., 2] * du_dt
    f_s = q_data[..., 1] * du_dr + q_data[..., 3] * du_ds + q_data[..., 4] * du_dt
    f_t = q_data[..., 2] * du_dr + q_data[..., 4] * du_ds + q_data[..., 5] * du_dt
    t0 = torch.einsum("eijk,ia->eajk", f_r, D_1d)
    t1 = torch.einsum("eijk,ia->eajk", f_s, B_1d)
    t2 = torch.einsum("eijk,ia->eajk", f_t, B_1d)
    sB = torch.einsum("eajk,jb->eabk", t0, B_1d) + torch.einsum("eajk,jb->eabk", t1, D_1d)
    sD = torch.einsum("eajk,jb->eabk", t2, B_1d)
    return torch.einsum("eabk,kc->eabc", sB, B_1d) + torch.einsum("eabk,kc->eabc", sD, D_1d)

def roofline_us(E, P, Q):
    bytes_rw = (E * (2 * P**3 + 6 * Q**3) + 2 * Q * P) * 4.0
    flops_elem = 2.0 * (2*P*P*Q*P + 3*P*Q*Q*P + 3*Q*Q*Q*P + 3*P*Q*Q*Q + 3*P*P*Q*Q + 2*P*P*P*Q) + 15.0 * Q**3
    return max(bytes_rw / HBM_PEAK_BPS, E * flops_elem / VEC_FP32_PEAK_FLOPS) * 1e6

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
        from solution import fem_hexahedral_stiffness
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, E, P, Q in [
        ("edge_e1_p3_q3",   1, 3, 3),
        ("edge_e7_p4_q5",   7, 4, 5),
        ("edge_e13_p5_q6", 13, 5, 6),
    ]:
        inp = make_fem_inputs(E, P, Q, 101 + E + P, dev)
        vr = ref_eager(*inp)
        vo = fem_hexahedral_stiffness(*inp)
        torch.npu.synchronize()
        if not torch.allclose(vo, vr, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "max_err": (vo - vr).abs().max().item(),
            })
            return

    cases = [
        ("fem_e512_p5_q5",  512,  5, 5),
        ("fem_e2048_p5_q5", 2048, 5, 5),
        ("fem_e4096_p5_q6", 4096, 5, 6),
        ("fem_e6144_p5_q6", 6144, 5, 6),
        ("fem_e8192_p5_q6", 8192, 5, 6),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, E, P, Q) in enumerate(cases):
        inp = make_fem_inputs(E, P, Q, 2026 + idx, dev)
        vr = ref_eager(*inp)
        vo = fem_hexahedral_stiffness(*inp)
        torch.npu.synchronize()
        if not torch.allclose(vo, vr, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_err": (vo - vr).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: fem_hexahedral_stiffness(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(E, P, Q)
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
