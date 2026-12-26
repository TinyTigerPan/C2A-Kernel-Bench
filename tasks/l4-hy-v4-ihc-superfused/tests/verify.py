import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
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
    banned = {"bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "sigmoid"}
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

def ref_eager(residual_in, x, post_in, weight, hc_scale, hc_base, norm_w,
              magnitude=2.0, hc_eps=0.0, rms_eps=1e-6, var_eps=1e-6):
    M, S, H = residual_in.shape
    if M == 0:
        return (torch.empty(0, H, dtype=torch.bfloat16, device=residual_in.device),
                torch.empty(0, 4, dtype=torch.float32, device=residual_in.device),
                residual_in)
    if x is not None:
        res_out = (post_in.unsqueeze(-1) * x.float().unsqueeze(1) + residual_in.float()).to(torch.bfloat16)
    else:
        res_out = residual_in
    R = res_out.float()
    R_flat = R.reshape(M, 4 * H)
    mixes = torch.matmul(R_flat, weight.t())
    rstd = torch.rsqrt(R_flat.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :4] * rstd * hc_scale[0] + hc_base[:4]) + hc_eps
    post_out = magnitude * torch.sigmoid(mixes[:, 4:] * rstd * hc_scale[1] + hc_base[4:]) + hc_eps
    y = (pre.unsqueeze(-1) * R).sum(dim=1)
    rnorm = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + var_eps)
    hidden = (y * rnorm * norm_w.float()).to(torch.bfloat16)
    return hidden, post_out, res_out

def roofline_us(M, H, has_post):
    b = (M * 4 * H + M * H + H) * 2.0 + 8 * 4 * H * 4.0 + M * 4 * 4.0
    if has_post:
        b += (M * H + M * 4 * H) * 2.0 + M * 4 * 4.0
    return (b / HBM_PEAK_BPS) * 1e6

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
        from solution import hy_v4_ihc_superfused
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edge_specs = [
        ("edge_m0",         0,  4096, True),
        ("edge_m1_nopost",  1,  2048, False),
        ("edge_m17_post",   17, 4096, True),
    ]
    for ename, M, H, hp in edge_specs:
        torch.manual_seed(800 + M)
        r_in = torch.randn(M, 4, H, dtype=torch.bfloat16, device=dev) * 0.5
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5 if hp else None
        p_in = torch.rand(M, 4, dtype=torch.float32, device=dev) * 0.5 if hp else None
        W = torch.randn(8, 4 * H, dtype=torch.float32, device=dev) * 0.02
        sc = torch.tensor([0.15, 0.25], dtype=torch.float32, device=dev)
        bs = torch.linspace(-0.2, 0.2, 8, dtype=torch.float32, device=dev)
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        oh, op, or_ = hy_v4_ihc_superfused(r_in, x, p_in, W, sc, bs, nw)
        torch.npu.synchronize()
        if M == 0:
            if oh.shape != (0, H) or op.shape != (0, 4):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            rh, rp, rr = ref_eager(r_in, x, p_in, W, sc, bs, nw)
            if not (torch.allclose(oh.float(), rh.float(), atol=3.5e-2, rtol=3.5e-2)
                    and torch.allclose(op, rp, atol=2e-3, rtol=2e-3)
                    and torch.allclose(or_.float(), rr.float(), atol=2e-2, rtol=2e-2)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "dh": (oh.float() - rh.float()).abs().max().item(),
                    "dp": (op - rp).abs().max().item(),
                })
                return

    cases = [
        ("decode_m32_h4096_post",    32,   4096, True),
        ("prefill_m256_h4096_post",  256,  4096, True),
        ("prefill_m512_h6144_post",  512,  6144, True),
        ("decode_m64_h6144_nopost",  64,   6144, False),
        ("prefill_m1024_h4096_post", 1024, 4096, True),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx_c, (name, M, H, has_post) in enumerate(cases):
        torch.manual_seed(3000 + idx_c)
        r_in = torch.randn(M, 4, H, dtype=torch.bfloat16, device=dev) * 0.5
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5 if has_post else None
        p_in = torch.rand(M, 4, dtype=torch.float32, device=dev) * 0.5 if has_post else None
        W = torch.randn(8, 4 * H, dtype=torch.float32, device=dev) * 0.02
        sc = torch.tensor([0.1, 0.1], dtype=torch.float32, device=dev)
        bs = torch.zeros(8, dtype=torch.float32, device=dev)
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)

        rh, rp, rr = ref_eager(r_in, x, p_in, W, sc, bs, nw)
        oh, op, or_ = hy_v4_ihc_superfused(r_in, x, p_in, W, sc, bs, nw)
        torch.npu.synchronize()
        if not (torch.allclose(oh.float(), rh.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(op, rp, atol=2e-3, rtol=2e-3)
                and torch.allclose(or_.float(), rr.float(), atol=2e-2, rtol=2e-2)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "dh": (oh.float() - rh.float()).abs().max().item(),
                "dp": (op - rp).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: hy_v4_ihc_superfused(r_in, x, p_in, W, sc, bs, nw), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(r_in, x, p_in, W, sc, bs, nw), warmup=5, iters=15)
        roof = roofline_us(M, H, has_post)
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
