import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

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
    banned = {"bmm", "einsum", "matmul", "mm", "na2d", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "unfold"}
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

def ref_eager(q, k, v, rpb, KS, scale=None):
    B, H, W, Heads, D = q.shape
    if scale is None: scale = D ** -0.5
    nh = KS // 2
    yi = torch.arange(H, device=q.device)
    xi = torch.arange(W, device=q.device)
    ni_start = (yi - nh).clamp(min=0, max=H - KS)
    nj_start = (xi - nh).clamp(min=0, max=W - KS)
    offs = torch.arange(KS, device=q.device)
    ky = ni_start[:, None] + offs[None, :]
    kx = nj_start[:, None] + offs[None, :]
    rpb_y = ky - yi[:, None] + (KS - 1)
    rpb_x = kx - xi[:, None] + (KS - 1)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = []
    for ki in range(KS):
        ky_i, rpb_yi = ky[:, ki], rpb_y[:, ki]
        for kj in range(KS):
            kx_j, rpb_xj = kx[:, kj], rpb_x[:, kj]
            k_sel = kf[:, ky_i][:, :, kx_j]
            dot = (qf * k_sel).sum(dim=-1) * scale
            bias = rpb[:, rpb_yi[:, None], rpb_xj[None, :]].permute(1, 2, 0).unsqueeze(0)
            scores.append(dot + bias)
    attn = torch.softmax(torch.stack(scores, dim=-1), dim=-1)
    out = torch.zeros_like(qf)
    idx = 0
    for ki in range(KS):
        ky_i = ky[:, ki]
        for kj in range(KS):
            kx_j = kx[:, kj]
            out = out + attn[..., idx:idx+1] * vf[:, ky_i][:, :, kx_j]
            idx += 1
    return out.to(torch.bfloat16)

def roofline_us(B, H, W, Heads, D, KS):
    bytes_rw = 4.0 * B * H * W * Heads * D * 2.0 + Heads * (2 * KS - 1) * (2 * KS - 1) * 4.0
    flops = 4.0 * B * H * W * Heads * KS * KS * D
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        from solution import natten_2d_neighborhood_attn
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_b0",     0, 8,  8, 4, 64, 5),
        ("edge_min_k5", 1, 5,  5, 2, 64, 5),
        ("edge_odd_k7", 1, 9, 11, 3, 64, 7),
    ]
    for ename, B, H, W, Heads, D, KS in edges:
        torch.manual_seed(101 + H + W)
        q = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*KS-1, 2*KS-1, dtype=torch.float32, device=dev) * 0.1
        got = natten_2d_neighborhood_attn(q, k, v, rpb, KS)
        torch.npu.synchronize()
        if B > 0:
            ref = ref_eager(q, k, v, rpb, KS)
            if not torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return

    cases = [
        ("nat_56x56_h4_k7",      1, 56, 56,  4, 64, 7),
        ("nat_28x28_h8_k7",      2, 28, 28,  8, 64, 7),
        ("dit_64x64_h12_k5",     1, 64, 64, 12, 64, 5),
        ("nat_64x64_h8_k7",      1, 64, 64,  8, 64, 7),
        ("video_32x32_b4_h8_k7", 4, 32, 32,  8, 64, 7),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, W, Heads, D, KS) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        q = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*KS-1, 2*KS-1, dtype=torch.float32, device=dev) * 0.1
        ref = ref_eager(q, k, v, rpb, KS)
        got = natten_2d_neighborhood_attn(q, k, v, rpb, KS)
        torch.npu.synchronize()
        if not torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (got.float() - ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: natten_2d_neighborhood_attn(q, k, v, rpb, KS), warmup=4, iters=12)
        t_eg = bench_us(lambda: ref_eager(q, k, v, rpb, KS), warmup=2, iters=6)
        roof = roofline_us(B, H, W, Heads, D, KS)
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
    gm_sp, gm_hap, gm_op, gm_hr = round(gm(sps), 4), round(gm(haps), 2), round(gm(ops), 3), round(gm(hratios), 4)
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
