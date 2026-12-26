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
    banned = {"bmm", "cdist", "einsum", "matmul", "norm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sqrt"}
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

def make_fape(B, N, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Rp, _ = torch.linalg.qr(torch.randn((B, N, 3, 3), generator=g))
    Rt, _ = torch.linalg.qr(torch.randn((B, N, 3, 3), generator=g))
    tp = torch.randn((B, N, 3), generator=g) * 15.0
    tt = tp + torch.randn((B, N, 3), generator=g) * 2.5
    xp = torch.randn((B, N, 3), generator=g) * 15.0
    xt = xp + torch.randn((B, N, 3), generator=g) * 2.5
    return tuple(t.to(dev).contiguous() for t in (Rp, tp, xp, Rt, tt, xt))

def ref_eager(Rp, tp, xp, Rt, tt, xt, clamp_dist=10.0, eps=1e-4):
    dp = xp.unsqueeze(1) - tp.unsqueeze(2)
    lp = torch.einsum("binm,bijn->bijm", Rp, dp)
    dt = xt.unsqueeze(1) - tt.unsqueeze(2)
    lt = torch.einsum("binm,bijn->bijm", Rt, dt)
    diff = lp - lt
    dist = torch.sqrt((diff * diff).sum(dim=-1) + eps)
    return dist.clamp(max=clamp_dist).mean(dim=-1) / clamp_dist

def roofline_us(B, N):
    bytes_rw = B * N * 31.0 * 4.0
    flops = B * N * N * 52.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=15):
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
        from solution import alphafold_fape_loss
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, N in [("edge_n1", 1, 1), ("edge_n17", 1, 17), ("edge_b2_n73", 2, 73)]:
        inp = make_fape(B, N, 101 + N, dev)
        ref = ref_eager(*inp)
        op = alphafold_fape_loss(*inp)
        torch.npu.synchronize()
        if not torch.allclose(op, ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, "max_err": (op - ref).abs().max().item()
            })
            return

    # Identical pred & true edge case -> sqrt(eps) / clamp_dist
    Rp, tp, xp, _, _, _ = make_fape(1, 32, 333, dev)
    op_id = alphafold_fape_loss(Rp, tp, xp, Rp, tp, xp, 10.0, 1e-4)
    torch.npu.synchronize()
    if not torch.allclose(op_id, torch.full_like(op_id, 0.001), atol=1e-4, rtol=1e-4):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "edge_identical"})
        return

    cases = [
        ("af3_monomer_b2_n256",  2,  256),
        ("af3_domain_b2_n512",   2,  512),
        ("af3_complex_b1_n1024", 1, 1024),
        ("af3_batch_b4_n384",    4,  384),
        ("af3_multimer_b2_n768", 2,  768),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N) in enumerate(cases):
        inp = make_fape(B, N, 2026 + idx, dev)
        ref = ref_eager(*inp)
        op = alphafold_fape_loss(*inp)
        torch.npu.synchronize()
        if not torch.allclose(op, ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, "max_err": (op - ref).abs().max().item()
            })
            return
        t_op = bench_us(lambda: alphafold_fape_loss(*inp), warmup=4, iters=15)
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(B, N)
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
