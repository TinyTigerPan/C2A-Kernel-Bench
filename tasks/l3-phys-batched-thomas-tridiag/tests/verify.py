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
    banned = {"bmm", "cholesky", "einsum", "inv", "linalg", "lu", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "solve", "tridiagonal"}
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

def ref_eager(dl, d, du, rhs):
    B, N = d.shape
    cp = torch.empty((B, N), dtype=torch.float32, device=d.device)
    dp = torch.empty((B, N), dtype=torch.float32, device=d.device)
    inv0 = 1.0 / d[:, 0]
    cp[:, 0] = (du[:, 0] * inv0) if N > 1 else 0.0
    dp[:, 0] = rhs[:, 0] * inv0
    for i in range(1, N):
        inv = 1.0 / (d[:, i] - dl[:, i] * cp[:, i - 1])
        cp[:, i] = (du[:, i] * inv) if i < N - 1 else 0.0
        dp[:, i] = (rhs[:, i] - dl[:, i] * dp[:, i - 1]) * inv
    x = torch.empty_like(dp)
    x[:, N - 1] = dp[:, N - 1]
    for i in range(N - 2, -1, -1):
        x[:, i] = dp[:, i] - cp[:, i] * x[:, i + 1]
    return x

def make_inputs(B, N, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    dl = (torch.rand((B, N), generator=g) - 0.5) * 1.2
    du = (torch.rand((B, N), generator=g) - 0.5) * 1.2
    dl[:, 0] = 0.0
    du[:, -1] = 0.0
    d = torch.abs(dl) + torch.abs(du) + 1.5 + torch.rand((B, N), generator=g)
    rhs = torch.randn((B, N), generator=g)
    return dl.to(dev).contiguous(), d.to(dev).contiguous(), du.to(dev).contiguous(), rhs.to(dev).contiguous()

def roofline_us(B, N):
    bytes_rw = 5.0 * B * N * 4.0
    flops = 8.0 * B * N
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
        from solution import batched_thomas_tridiag
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, N in [
        ("edge_b1_n1",   1,  1),
        ("edge_b7_n3",   7,  3),
        ("edge_b33_n65", 33, 65),
    ]:
        dl, d, du, rhs = make_inputs(B, N, 101 + B + N, dev)
        x_ref = ref_eager(dl, d, du, rhs)
        x_op = batched_thomas_tridiag(dl, d, du, rhs)
        torch.npu.synchronize()
        if not torch.allclose(x_op, x_ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "diff": (x_op - x_ref).abs().max().item(),
            })
            return

    cases = [
        ("thomas_b1024_n64",   1024,  64),
        ("thomas_b4096_n128",  4096, 128),
        ("thomas_b8192_n256",  8192, 256),
        ("thomas_b16384_n128", 16384, 128),
        ("thomas_b4096_n512",  4096, 512),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N) in enumerate(cases):
        dl, d, du, rhs = make_inputs(B, N, 2026 + idx, dev)
        x_ref = ref_eager(dl, d, du, rhs)
        x_op = batched_thomas_tridiag(dl, d, du, rhs)
        torch.npu.synchronize()
        if not torch.allclose(x_op, x_ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (x_op - x_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: batched_thomas_tridiag(dl, d, du, rhs))
        t_eg = bench_us(lambda: ref_eager(dl, d, du, rhs), warmup=2, iters=5)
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
