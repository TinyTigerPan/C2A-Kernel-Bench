import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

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
    banned = {"_scaled_mm", "addmm", "bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quant_matmul", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention"}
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

def build_fp8_e4m3fn_lut(device):
    vals = []
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            vals.append(s * (m * (2.0 ** -9)))
        elif e == 15 and m == 7:
            vals.append(0.0)
        else:
            vals.append(s * (1.0 + m * 0.125) * (2.0 ** (e - 7)))
    return torch.tensor(vals, dtype=torch.float32, device=device)

def sample_finite_fp8_u8(shape, device):
    # Exclude 0x7F and 0xFF (NaN in E4M3FN) and extreme large exps so outputs stay O(1)
    # Sample biased exp in 0..10 (values up to 15.0) with random sign & mantissa
    sign = torch.randint(0, 2, shape, dtype=torch.uint8, device=device) << 7
    exp = torch.randint(0, 11, shape, dtype=torch.uint8, device=device) << 3
    man = torch.randint(0, 8, shape, dtype=torch.uint8, device=device)
    return sign | exp | man

def ref_eager(a_q, b_q, a_scale, b_scale, lut):
    M, K = a_q.shape
    N = b_q.shape[0]
    if M == 0:
        return torch.empty(0, N, dtype=torch.bfloat16, device=a_q.device)
    a_f = lut[a_q.long()].view(M, K // 128, 128) * a_scale.unsqueeze(-1)
    b_f = lut[b_q.long()].view(N // 128, 128, K // 128, 128) * b_scale.unsqueeze(1).unsqueeze(-1)
    return torch.matmul(a_f.view(M, K).to(torch.bfloat16), b_f.view(N, K).to(torch.bfloat16).t())


def roofline_us(M, N, K):
    total_bytes = M * K * 1.0 + N * K * 1.0 + M * (K / 128.0) * 4.0 + (N / 128.0) * (K / 128.0) * 4.0 + M * N * 2.0
    flops = 2.0 * M * N * K
    return max(total_bytes / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        from solution import w8a8_blockwise_fp8_gemm
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    lut = build_fp8_e4m3fn_lut(dev)
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edge_specs = [
        ("edge_m0",              0, 128, 128, False),
        ("edge_m1_subnormals",   1, 128, 128, True),
        ("edge_m13_n256_k256",  13, 256, 256, False),
        ("edge_m33_n512_k384",  33, 512, 384, False),
    ]
    for ename, M, N, K, test_sub in edge_specs:
        torch.manual_seed(701 + M + N)
        a_q = sample_finite_fp8_u8((M, K), dev)
        b_q = sample_finite_fp8_u8((N, K), dev)
        if M > 0 and test_sub:
            # Test exact FP8 subnormal codes 0x00..0x07 and 0x80..0x87 and large finite 0x7E
            pat = torch.arange(128, dtype=torch.int32, device=dev).to(torch.uint8)
            a_q[0, :] = torch.where(pat == 0x7F, torch.zeros_like(pat), pat)
        a_sc = torch.rand(M, K // 128, dtype=torch.float32, device=dev) * 0.05 + 0.01
        b_sc = torch.rand(N // 128, K // 128, dtype=torch.float32, device=dev) * 0.05 + 0.01
        y_op = w8a8_blockwise_fp8_gemm(a_q, b_q, a_sc, b_sc)
        torch.npu.synchronize()
        if y_op.shape != (M, N) or y_op.dtype != torch.bfloat16:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "bad_shape": str(y_op.shape)})
            return
        if M > 0:
            y_ref = ref_eager(a_q, b_q, a_sc, b_sc, lut)
            if not torch.allclose(y_op.float(), y_ref.float(), atol=4e-2, rtol=4e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                             {"anti_cheat_msg": ac_msg, "failed_edge": ename,
                              "max_diff": (y_op.float() - y_ref.float()).abs().max().item()})
                return

    cases = [
        ("decode_m16_n4096_k4096",    16, 4096, 4096),
        ("prefill_m256_n4096_k4096", 256, 4096, 4096),
        ("prefill_m1024_n4096_k4096", 1024, 4096, 4096),
        ("decode_m64_n7168_k2048",    64, 7168, 2048),
        ("prefill_m512_n7168_k4096", 512, 7168, 4096),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        a_q = sample_finite_fp8_u8((M, K), dev)
        b_q = sample_finite_fp8_u8((N, K), dev)
        a_sc = torch.rand(M, K // 128, dtype=torch.float32, device=dev) * 0.05 + 0.01
        b_sc = torch.rand(N // 128, K // 128, dtype=torch.float32, device=dev) * 0.05 + 0.01
        y_ref = ref_eager(a_q, b_q, a_sc, b_sc, lut)
        y_op = w8a8_blockwise_fp8_gemm(a_q, b_q, a_sc, b_sc)
        torch.npu.synchronize()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=4e-2, rtol=4e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (y_op.float() - y_ref.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: w8a8_blockwise_fp8_gemm(a_q, b_q, a_sc, b_sc), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(a_q, b_q, a_sc, b_sc, lut), warmup=5, iters=15)
        roof = roofline_us(M, N, K)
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
