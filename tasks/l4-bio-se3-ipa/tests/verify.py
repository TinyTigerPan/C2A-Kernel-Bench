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
    banned = {"bmm", "cdist", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_fusion_attention", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "sqrt"}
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

def ref_eager(R, t, q_s, k_s, v_s, q_p, k_p, v_p, pair_bias, gamma, w_L=0.5773502691896257):
    B, H, N, C = q_s.shape
    R_e = R.unsqueeze(1)
    t_e = t.unsqueeze(1).unsqueeze(3)
    Q_p = torch.einsum("bhnij,bhnpj->bhnpi", R_e, q_p) + t_e
    K_p = torch.einsum("bhnij,bhnpj->bhnpi", R_e, k_p) + t_e
    V_p = torch.einsum("bhnij,bhnpj->bhnpi", R_e, v_p) + t_e
    scalar_logits = torch.matmul(q_s, k_s.transpose(-1, -2)) / math.sqrt(C)
    diff = Q_p.unsqueeze(3) - K_p.unsqueeze(2)
    dist_sq = (diff * diff).sum(dim=(-1, -2))
    logits = w_L * (scalar_logits + pair_bias - 0.5 * gamma.view(1, H, 1, 1) * dist_sq)
    alpha = torch.softmax(logits, dim=-1)
    out_s = torch.matmul(alpha, v_s)
    P_glob = torch.einsum("bhij,bhjpc->bhipc", alpha, V_p)
    delta = P_glob - t_e
    out_p = torch.einsum("bhnji,bhnpj->bhnpi", R_e, delta)
    out_p_norm = torch.sqrt((out_p * out_p).sum(dim=-1) + 1e-8)
    return out_s, out_p, out_p_norm

def make_ipa_inputs(B, H, N, C, P_qk, P_v, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((B, N, 3, 3), generator=g)
    Q, _ = torch.linalg.qr(A)
    det = torch.linalg.det(Q)
    Q[det < 0, :, 0] *= -1.0
    R = Q.to(dev).contiguous()
    t = (torch.randn((B, N, 3), generator=g) * 5.0).to(dev).contiguous()
    q_s = (torch.randn((B, H, N, C), generator=g) * 0.5).to(dev).contiguous()
    k_s = (torch.randn((B, H, N, C), generator=g) * 0.5).to(dev).contiguous()
    v_s = (torch.randn((B, H, N, C), generator=g) * 0.5).to(dev).contiguous()
    q_p = (torch.randn((B, H, N, P_qk, 3), generator=g) * 0.5).to(dev).contiguous()
    k_p = (torch.randn((B, H, N, P_qk, 3), generator=g) * 0.5).to(dev).contiguous()
    v_p = (torch.randn((B, H, N, P_v, 3), generator=g) * 0.5).to(dev).contiguous()
    pb = (torch.randn((B, H, N, N), generator=g) * 0.3).to(dev).contiguous()
    gamma = (torch.rand((H,), generator=g) * 0.15 + 0.05).to(dev).contiguous()
    return R, t, q_s, k_s, v_s, q_p, k_p, v_p, pb, gamma

def roofline_us(B, H, N, C, P_qk, P_v):
    bytes_rw = (
        B * N * 12 + 4 * B * H * N * C + B * H * N * (2 * P_qk + 2 * P_v) * 3
        + B * H * N * P_v + B * H * N * N + H
    ) * 4.0
    flops = B * H * N * N * (4 * C + 9 * P_qk + 6 * P_v + 6)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        from solution import se3_ipa
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, H, N, C, Pqk, Pv in [
        ("edge_n1", 1, 2, 1, 16, 4, 8),
        ("edge_n17", 1, 4, 17, 16, 4, 8),
    ]:
        inps = make_ipa_inputs(B, H, N, C, Pqk, Pv, 101 + N, dev)
        os_r, op_r, on_r = ref_eager(*inps)
        os_o, op_o, on_o = se3_ipa(*inps)
        torch.npu.synchronize()
        if not (torch.allclose(os_o, os_r, atol=1e-3, rtol=1e-3)
                and torch.allclose(op_o, op_r, atol=1e-3, rtol=1e-3)
                and torch.allclose(on_o, on_r, atol=1e-3, rtol=1e-3)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            return

    cases = [
        ("ipa_b1_h8_n128",  1,  8, 128, 16, 4, 8),
        ("ipa_b2_h8_n192",  2,  8, 192, 16, 4, 8),
        ("ipa_b1_h12_n256", 1, 12, 256, 16, 4, 8),
        ("ipa_b2_h12_n128", 2, 12, 128, 16, 4, 8),
        ("ipa_b1_h8_n384",  1,  8, 384, 16, 4, 8),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, N, C, Pqk, Pv) in enumerate(cases):
        inps = make_ipa_inputs(B, H, N, C, Pqk, Pv, 2026 + idx, dev)
        os_r, op_r, on_r = ref_eager(*inps)
        os_o, op_o, on_o = se3_ipa(*inps)
        torch.npu.synchronize()
        if not (torch.allclose(os_o, os_r, atol=1e-3, rtol=1e-3)
                and torch.allclose(op_o, op_r, atol=1e-3, rtol=1e-3)
                and torch.allclose(on_o, on_r, atol=1e-3, rtol=1e-3)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "ds": (os_o - os_r).abs().max().item(),
                "dp": (op_o - op_r).abs().max().item(),
                "dn": (on_o - on_r).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: se3_ipa(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=8)
        roof = roofline_us(B, H, N, C, Pqk, Pv)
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
