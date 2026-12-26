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
    banned = {"bmm", "einsum", "gather", "index_add", "index_add_", "index_select", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "repeat_interleave", "scaled_dot_product_attention", "scatter_add", "scatter_add_", "sparse", "spmm"}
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

def make_powerlaw_csr(M, K, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(M, generator=g)
    deg = torch.zeros(M, dtype=torch.int32)
    low = u < 0.90
    med = (u >= 0.90) & (u < 0.98)
    hub = u >= 0.98
    deg[low] = torch.randint(0, 17, (int(low.sum()),), generator=g, dtype=torch.int32)
    deg[med] = torch.randint(16, min(97, K + 1), (int(med.sum()),), generator=g, dtype=torch.int32)
    hi_hub = min(1024, K)
    lo_hub = min(256, hi_hub)
    deg[hub] = torch.randint(lo_hub, hi_hub + 1, (int(hub.sum()),), generator=g, dtype=torch.int32)
    row_ptr = torch.zeros(M + 1, dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(deg, dim=0)
    nnz = int(row_ptr[-1].item())
    col_idx = torch.randint(0, K, (nnz,), generator=g, dtype=torch.int32)
    values = (torch.rand(nnz, generator=g, dtype=torch.float32) - 0.5) * 0.4
    return row_ptr.to(dev).contiguous(), col_idx.to(dev).contiguous(), values.to(dev).contiguous()

def ref_eager(row_ptr, col_idx, values, B_mat):
    M = row_ptr.size(0) - 1
    N = B_mat.size(1)
    if values.numel() == 0:
        return torch.zeros((M, N), dtype=torch.float32, device=B_mat.device)
    counts = (row_ptr[1:] - row_ptr[:-1]).long()
    row_ids = torch.repeat_interleave(torch.arange(M, device=B_mat.device), counts)
    gathered = B_mat.index_select(0, col_idx.long()) * values.unsqueeze(1)
    C = torch.zeros((M, N), dtype=torch.float32, device=B_mat.device)
    C.index_add_(0, row_ids, gathered)
    return C

def roofline_us(M, K, N, NNZ):
    bytes_rw = (M + 1) * 4.0 + NNZ * 8.0 + (K + M) * N * 4.0
    flops = 2.0 * NNZ * N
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
        from solution import csr_spmm_balanced
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: empty rows & small
    rp = torch.tensor([0, 0, 3, 3, 3, 5, 5, 8, 8], dtype=torch.int32, device=dev)
    ci = torch.tensor([0, 2, 5, 1, 7, 3, 4, 6], dtype=torch.int32, device=dev)
    va = torch.tensor([0.5, -0.3, 1.2, 0.8, -0.4, 0.2, 0.9, -0.7], dtype=torch.float32, device=dev)
    bm = torch.randn(8, 64, dtype=torch.float32, device=dev)
    c_ref = ref_eager(rp, ci, va, bm)
    c_op = csr_spmm_balanced(rp, ci, va, bm)
    torch.npu.synchronize()
    if not torch.allclose(c_op, c_ref, atol=1e-3, rtol=1e-3):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_empty_rows",
            "diff": (c_op - c_ref).abs().max().item(),
        })
        return

    # Edge 2: extreme single hub + sparse tail
    deg = torch.zeros(128, dtype=torch.int32)
    deg[0] = 128
    deg[1:] = torch.arange(127, dtype=torch.int32) % 3
    rp2 = torch.zeros(129, dtype=torch.int32)
    rp2[1:] = torch.cumsum(deg, dim=0)
    nnz2 = int(rp2[-1].item())
    torch.manual_seed(777)
    ci2 = torch.randint(0, 128, (nnz2,), dtype=torch.int32, device=dev)
    va2 = (torch.rand(nnz2, device=dev) - 0.5) * 0.5
    bm2 = torch.randn(128, 128, device=dev) * 0.5
    rp2 = rp2.to(dev)
    c_ref = ref_eager(rp2, ci2, va2, bm2)
    c_op = csr_spmm_balanced(rp2, ci2, va2, bm2)
    torch.npu.synchronize()
    if not torch.allclose(c_op, c_ref, atol=1e-3, rtol=1e-3):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_extreme_hub",
            "diff": (c_op - c_ref).abs().max().item(),
        })
        return

    cases = [
        ("spmm_m4096_n64_skew",   4096,  4096,  64),
        ("spmm_m8192_n128_skew",  8192,  8192, 128),
        ("spmm_m16384_n64_skew",  16384, 16384, 64),
        ("spmm_m16384_n128_skew", 16384, 16384, 128),
        ("spmm_m32768_n128_skew", 32768, 32768, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, K, N) in enumerate(cases):
        rp, ci, va = make_powerlaw_csr(M, K, 2026 + idx, dev)
        torch.manual_seed(3026 + idx)
        B_mat = torch.randn(K, N, dtype=torch.float32, device=dev) * 0.5
        c_ref = ref_eager(rp, ci, va, B_mat)
        c_op = csr_spmm_balanced(rp, ci, va, B_mat)
        torch.npu.synchronize()
        if not torch.allclose(c_op, c_ref, atol=1e-3, rtol=1e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (c_op - c_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: csr_spmm_balanced(rp, ci, va, B_mat))
        t_eg = bench_us(lambda: ref_eager(rp, ci, va, B_mat), warmup=2, iters=6)
        roof = roofline_us(M, K, N, int(va.numel()))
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
