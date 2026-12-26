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
    banned = {"bmm", "einsum", "matmul", "mm", "na2d", "na3d", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "unfold"}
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

def ref_eager(q, k, v, rpb, kt, kh, kw, sm_scale=None):
    B, T, H, W, Heads, D = q.shape
    if sm_scale is None: sm_scale = D ** -0.5
    nt, nh, nw = kt // 2, kh // 2, kw // 2
    ti = torch.arange(T, device=q.device)
    yi = torch.arange(H, device=q.device)
    xi = torch.arange(W, device=q.device)
    t0 = (ti - nt).clamp(min=0, max=T - kt)
    h0 = (yi - nh).clamp(min=0, max=H - kh)
    w0 = (xi - nw).clamp(min=0, max=W - kw)
    kt_i = t0[:, None] + torch.arange(kt, device=q.device)[None, :]
    kh_i = h0[:, None] + torch.arange(kh, device=q.device)[None, :]
    kw_i = w0[:, None] + torch.arange(kw, device=q.device)[None, :]
    rt = kt_i - ti[:, None] + (kt - 1)
    rh = kh_i - yi[:, None] + (kh - 1)
    rw = kw_i - xi[:, None] + (kw - 1)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = []
    for dt in range(kt):
        tt, r_t = kt_i[:, dt], rt[:, dt]
        kf_t = kf[:, tt]
        for dh in range(kh):
            yy, r_h = kh_i[:, dh], rh[:, dh]
            kf_th = kf_t[:, :, yy]
            for dw in range(kw):
                xx, r_w = kw_i[:, dw], rw[:, dw]
                k_sel = kf_th[:, :, :, xx]
                dot = (qf * k_sel).sum(dim=-1) * sm_scale
                bias = rpb[:, r_t[:, None, None], r_h[None, :, None], r_w[None, None, :]].permute(1, 2, 3, 0).unsqueeze(0)
                scores.append(dot + bias)
    attn = torch.softmax(torch.stack(scores, dim=-1), dim=-1)
    out = torch.zeros_like(qf)
    idx = 0
    for dt in range(kt):
        vf_t = vf[:, kt_i[:, dt]]
        for dh in range(kh):
            vf_th = vf_t[:, :, kh_i[:, dh]]
            for dw in range(kw):
                out = out + attn[..., idx:idx+1] * vf_th[:, :, :, kw_i[:, dw]]
                idx += 1
    return out.to(torch.bfloat16)

def roofline_us(B, T, H, W, Heads, D, kt, kh, kw):
    bytes_rw = 4.0 * B * T * H * W * Heads * D * 2.0 + Heads * (2*kt-1) * (2*kh-1) * (2*kw-1) * 4.0
    flops = 4.0 * B * T * H * W * Heads * (kt * kh * kw) * D
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
        from solution import natten_3d_spatiotemporal_attn
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_b0",       0, 4, 8, 8, 2, 64, 3, 3, 3),
        ("edge_min_k333", 1, 3, 3, 3, 2, 32, 3, 3, 3),
        ("edge_odd_k355", 1, 5, 7, 9, 3, 64, 3, 5, 5),
    ]
    for ename, B, T, H, W, Heads, D, kt, kh, kw in edges:
        torch.manual_seed(101 + T + H + W)
        q = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*kt-1, 2*kh-1, 2*kw-1, dtype=torch.float32, device=dev) * 0.1
        got = natten_3d_spatiotemporal_attn(q, k, v, rpb, kt, kh, kw)
        torch.npu.synchronize()
        if B > 0:
            ref = ref_eager(q, k, v, rpb, kt, kh, kw)
            if not torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": (got.float() - ref.float()).abs().max().item(),
                })
                return

    cases = [
        ("vid_t4_12x12_h4_k333_d64",    1, 4, 12, 12, 4, 64, 3, 3, 3),
        ("vid_t6_16x16_h4_k333_d64",    1, 6, 16, 16, 4, 64, 3, 3, 3),
        ("vid_t4_12x12_h8_k355_d32",    1, 4, 12, 12, 8, 32, 3, 5, 5),
        ("vid_t8_16x16_h8_k333_d64",    1, 8, 16, 16, 8, 64, 3, 3, 3),
        ("vid_b2_t6_12x12_h4_k355_d64", 2, 6, 12, 12, 4, 64, 3, 5, 5),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, T, H, W, Heads, D, kt, kh, kw) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        q = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*kt-1, 2*kh-1, 2*kw-1, dtype=torch.float32, device=dev) * 0.1
        ref = ref_eager(q, k, v, rpb, kt, kh, kw)
        got = natten_3d_spatiotemporal_attn(q, k, v, rpb, kt, kh, kw)
        torch.npu.synchronize()
        if not torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (got.float() - ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: natten_3d_spatiotemporal_attn(q, k, v, rpb, kt, kh, kw), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(q, k, v, rpb, kt, kh, kw), warmup=2, iters=5)
        roof = roofline_us(B, T, H, W, Heads, D, kt, kh, kw)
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
