import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
H = 7168
HBM_PEAK_BPS = 1.6e12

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
    banned = {"bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "softmax"}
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

def ref_eager(prefix, delta, blocks, norm_w, qk_w, out_norm_w, num_blocks, write_idx=-1, eps=1e-6, out_eps=1e-6):
    p = (prefix + delta) if delta is not None else prefix
    if delta is not None:
        prefix.copy_(p)
    if write_idx >= 0:
        blocks[:, write_idx, :].copy_(p)
    if num_blocks > 0:
        V = torch.cat([blocks[:, :num_blocks, :], p.unsqueeze(1)], dim=1).float()
    else:
        V = p.unsqueeze(1).float()
    Q = qk_w.float() * norm_w.float()
    rsig = torch.rsqrt(V.pow(2).mean(dim=-1) + eps)
    logits = (V * Q).sum(dim=-1) * rsig
    alpha = torch.softmax(logits, dim=-1)
    y = (alpha.unsqueeze(-1) * V).sum(dim=1)
    if out_norm_w is not None:
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + out_eps) * out_norm_w.float()
    return y.to(torch.bfloat16)

def roofline_us(M, num_blocks, has_delta, has_out_norm, write_idx):
    N = num_blocks + 1
    elems = (N + (1 if has_delta else 0) + 1 + (1 if has_delta else 0) + (1 if write_idx >= 0 else 0)) * M * H + (2 + (1 if has_out_norm else 0)) * H
    return (elems * 2.0 / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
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
        from solution import kimi_k3_attn_res
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge correctness checks (M=0, M=1, num_blocks=0, delta=None, out_norm=None, write_idx>=0)
    edge_specs = [
        ("edge_m0",        0,  4, True,  True,  -1),
        ("edge_m1_nb0",    1,  0, False, False, -1),
        ("edge_m7_nb3_wr",  7,  3, True,  False,  3),
        ("edge_m33_nb7_wr", 33, 7, False, True,   7),
    ]
    for ename, M, nb, hd, hon, wi in edge_specs:
        torch.manual_seed(101 + M + nb)
        p0 = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        delta = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.1 if hd else None
        b0 = torch.randn(M, 8, H, dtype=torch.bfloat16, device=dev) * 0.5
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        qkw = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.02
        onw = torch.randn(H, dtype=torch.bfloat16, device=dev) if hon else None
        p_op, b_op = p0.clone(), b0.clone()
        y_op = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
        kimi_k3_attn_res(p_op, delta, b_op, nw, qkw, onw, y_op, nb, wi)
        torch.npu.synchronize()
        if M > 0:
            p_ref, b_ref = p0.clone(), b0.clone()
            y_ref = ref_eager(p_ref, delta, b_ref, nw, qkw, onw, nb, wi)
            if not (torch.allclose(y_op.float(), y_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                    and torch.allclose(p_op.float(), p_ref.float(), atol=2e-2, rtol=2e-2)
                    and torch.allclose(b_op.float(), b_ref.float(), atol=2e-2, rtol=2e-2)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return

    cases = [
        ("decode_16_nb8_outnorm",    16,   8, True, True,  -1),
        ("decode_64_nb8_outnorm",    64,   8, True, True,  -1),
        ("prefill_512_nb8_outnorm",  512,  8, True, True,  -1),
        ("prefill_2048_nb8_outnorm", 2048, 8, True, True,  -1),
        ("prefill_1024_nb6_write",   1024, 6, True, False,  6),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, nb, hd, hon, wi) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        p0 = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        delta = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.1 if hd else None
        b0 = torch.randn(M, 8, H, dtype=torch.bfloat16, device=dev) * 0.5
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        qkw = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.02
        onw = torch.randn(H, dtype=torch.bfloat16, device=dev) if hon else None

        p_ref, b_ref = p0.clone(), b0.clone()
        y_ref = ref_eager(p_ref, delta, b_ref, nw, qkw, onw, nb, wi)

        p_op, b_op = p0.clone(), b0.clone()
        y_op = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
        kimi_k3_attn_res(p_op, delta, b_op, nw, qkw, onw, y_op, nb, wi)
        torch.npu.synchronize()

        ok_y = torch.allclose(y_op.float(), y_ref.float(), atol=3.5e-2, rtol=3.5e-2)
        ok_p = torch.allclose(p_op.float(), p_ref.float(), atol=2e-2, rtol=2e-2)
        ok_b = torch.allclose(b_op.float(), b_ref.float(), atol=2e-2, rtol=2e-2)
        if not (ok_y and ok_p and ok_b):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg,
                "failed_case": name,
                "diff_y": (y_op.float() - y_ref.float()).abs().max().item(),
                "diff_p": (p_op.float() - p_ref.float()).abs().max().item(),
                "diff_b": (b_op.float() - b_ref.float()).abs().max().item(),
            })
            return

        p_t = p0.clone()
        d_t = torch.zeros_like(delta) if delta is not None else None
        b_t = b0.clone()
        t_op = bench_us(lambda: kimi_k3_attn_res(p_t, d_t, b_t, nw, qkw, onw, y_op, nb, wi), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(p_t, d_t, b_t, nw, qkw, onw, nb, wi), warmup=5, iters=15)
        roof = roofline_us(M, nb, hd, hon, wi)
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
