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
    banned = {"bmm", "einsum", "gather", "index_select", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter", "where"}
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

def make_qsv_inputs(n, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = 1 << n
    sv_re = torch.randn((N,), generator=g, dtype=torch.float32)
    sv_im = torch.randn((N,), generator=g, dtype=torch.float32)
    norm = torch.sqrt((sv_re * sv_re + sv_im * sv_im).sum()).clamp(min=1e-12)
    sv_re = sv_re / norm
    sv_im = sv_im / norm
    A = torch.complex(
        torch.randn((4, 4), generator=g, dtype=torch.float32),
        torch.randn((4, 4), generator=g, dtype=torch.float32),
    )
    Q_mat, _ = torch.linalg.qr(A)
    return sv_re.to(dev).contiguous(), sv_im.to(dev).contiguous(), Q_mat.real.to(dev).contiguous(), Q_mat.imag.to(dev).contiguous()

def ref_eager(sv_re, sv_im, gate_re, gate_im, target0, target1, ctrl_mask):
    dev = sv_re.device
    N = sv_re.numel()
    q = torch.arange(N >> 2, device=dev, dtype=torch.long)
    m0_lo = (1 << target0) - 1
    tmp = ((q & ~m0_lo) << 1) | (q & m0_lo)
    m1_lo = (1 << target1) - 1
    base = ((tmp & ~m1_lo) << 1) | (tmp & m1_lo)
    m0 = 1 << target0
    m1 = 1 << target1
    idx = torch.stack([base, base | m0, base | m1, base | m0 | m1], dim=1)
    sr = sv_re[idx]; si = sv_im[idx]
    or_v = sr @ gate_re.t() - si @ gate_im.t()
    oi_v = sr @ gate_im.t() + si @ gate_re.t()
    ctrl = ((base & ctrl_mask) == ctrl_mask).unsqueeze(1)
    or_v = torch.where(ctrl, or_v, sr)
    oi_v = torch.where(ctrl, oi_v, si)
    out_re = torch.empty_like(sv_re); out_im = torch.empty_like(sv_im)
    out_re[idx] = or_v; out_im[idx] = oi_v
    return out_re, out_im

def roofline_us(n):
    N = 1 << n
    bytes_rw = N * 4 * 4.0
    flops = (N >> 2) * 120.0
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
        from solution import quantum_statevector_2q_gate
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, n, t0, t1, cm in [
        ("edge_n3_t0_t2_c1", 3, 0, 2, (1 << 1)),
        ("edge_n5_t1_t4_c0", 5, 1, 4, (1 << 0) | (1 << 3)),
        ("edge_n6_t0_t3_c2", 6, 0, 3, (1 << 2) | (1 << 5)),
        ("edge_n7_t3_t6_c1", 7, 3, 6, (1 << 1)),
    ]:
        sr, si, gr, gi = make_qsv_inputs(n, 101 + n + t1, dev)
        rr, ri = ref_eager(sr, si, gr, gi, t0, t1, cm)
        orr, ori = quantum_statevector_2q_gate(sr, si, gr, gi, t0, t1, cm)
        torch.npu.synchronize()
        if not (torch.allclose(orr, rr, atol=1e-5, rtol=1e-5) and torch.allclose(ori, ri, atol=1e-5, rtol=1e-5)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "dr": (orr - rr).abs().max().item(), "di": (ori - ri).abs().max().item(),
            })
            return

    cases = [
        ("qsv_n16_t0_t1_c0",  16, 0,  1, 0),
        ("qsv_n18_t2_t11_c2", 18, 2, 11, (1 << 5) | (1 << 14)),
        ("qsv_n20_t4_t15_c3", 20, 4, 15, (1 << 0) | (1 << 7) | (1 << 18)),
        ("qsv_n20_t0_t19_c1", 20, 0, 19, (1 << 10)),
        ("qsv_n20_t8_t12_c0", 20, 8, 12, 0),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, n, t0, t1, cm) in enumerate(cases):
        sr, si, gr, gi = make_qsv_inputs(n, 3036 + idx, dev)
        rr, ri = ref_eager(sr, si, gr, gi, t0, t1, cm)
        orr, ori = quantum_statevector_2q_gate(sr, si, gr, gi, t0, t1, cm)
        torch.npu.synchronize()
        if not (torch.allclose(orr, rr, atol=1e-5, rtol=1e-5) and torch.allclose(ori, ri, atol=1e-5, rtol=1e-5)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "dr": (orr - rr).abs().max().item(), "di": (ori - ri).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: quantum_statevector_2q_gate(sr, si, gr, gi, t0, t1, cm))
        t_eg = bench_us(lambda: ref_eager(sr, si, gr, gi, t0, t1, cm), warmup=3, iters=10)
        roof = roofline_us(n)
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
