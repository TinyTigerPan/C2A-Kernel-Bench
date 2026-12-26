import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313e12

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
    banned = {"addmm", "bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sigmoid", "silu"}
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

def ref_eager(xn, w_down, R):
    acc = F.linear(xn.float(), w_down[:R + 4].float())
    lr = F.silu(acc[:, :R] * 0.25).to(torch.bfloat16)
    inj = acc[:, R:R + 4].to(torch.bfloat16)
    return lr, inj

def roofline_us(M, HD, R):
    DN = R + 4
    bytes_rw = (M * HD + DN * HD + M * DN) * 2.0
    flops = 2.0 * M * HD * DN
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=6, iters=20):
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
        from solution import qwen4_hc_down_silu
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: M=0, M=1, M=7 (non-multiple of 4), padded w_down rows (R+12)
    edge_specs = [
        ("edge_m0",       0,  10240, 320, 324),
        ("edge_m1_10240", 1,  10240, 320, 324),
        ("edge_m7_8192",  7,  8192,  256, 268),
        ("edge_m19_pad",  19, 10240, 320, 336),
    ]
    for ename, M, HD, R, NW in edge_specs:
        torch.manual_seed(101 + M + R)
        xn = torch.randn(M, HD, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(NW, HD, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(HD))
        lr = torch.full((M, R), float("nan"), dtype=torch.bfloat16, device=dev)
        inj = torch.full((M, 4), float("nan"), dtype=torch.bfloat16, device=dev)
        qwen4_hc_down_silu(lr, inj, xn, w)
        torch.npu.synchronize()
        if M > 0:
            lr_ref, inj_ref = ref_eager(xn, w, R)
            if not (torch.allclose(lr.float(), lr_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                    and torch.allclose(inj.float(), inj_ref.float(), atol=3.5e-2, rtol=3.5e-2)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "diff_lr": (lr.float() - lr_ref.float()).abs().max().item(),
                    "diff_inj": (inj.float() - inj_ref.float()).abs().max().item(),
                })
                return

    cases = [
        ("decode_16_HD10240_R320",    16,   10240, 320),
        ("decode_64_HD10240_R320",    64,   10240, 320),
        ("prefill_512_HD10240_R320",  512,  10240, 320),
        ("prefill_2048_HD10240_R320", 2048, 10240, 320),
        ("prefill_1024_HD8192_R256",  1024, 8192,  256),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, HD, R) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        xn = torch.randn(M, HD, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(R + 4, HD, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(HD))
        lr = torch.full((M, R), float("nan"), dtype=torch.bfloat16, device=dev)
        inj = torch.full((M, 4), float("nan"), dtype=torch.bfloat16, device=dev)
        qwen4_hc_down_silu(lr, inj, xn, w)
        torch.npu.synchronize()
        lr_ref, inj_ref = ref_eager(xn, w, R)
        if not (torch.allclose(lr.float(), lr_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(inj.float(), inj_ref.float(), atol=3.5e-2, rtol=3.5e-2)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff_lr": (lr.float() - lr_ref.float()).abs().max().item(),
                "diff_inj": (inj.float() - inj_ref.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: qwen4_hc_down_silu(lr, inj, xn, w), warmup=5, iters=15)
        t_eg = bench_us(lambda: ref_eager(xn, w, R), warmup=5, iters=15)
        roof = roofline_us(M, HD, R)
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
