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
    banned = {"addmm", "bmm", "conv3d", "einsum", "index_add_", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention"}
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

def make_lidar_rulebook(N_active, seed, dev="npu:0"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    nbr = torch.full((N_active, 27), -1, dtype=torch.int32)
    nbr[:, 13] = torch.arange(N_active, dtype=torch.int32)
    mask = torch.rand((N_active, 27), generator=g) < 0.28
    mask[:, 13] = False
    rand_nb = torch.randint(0, max(1, N_active), (N_active, 27), generator=g, dtype=torch.int32)
    nbr = torch.where(mask, rand_nb, nbr)
    return nbr.to(dev)

def ref_eager(features, weight, bias, neighbor_idx):
    N, C_in = features.shape
    C_out = weight.size(2)
    out = bias.float().unsqueeze(0).expand(N, C_out).clone()
    ff, wf = features.float(), weight.float()
    for k in range(27):
        nb = neighbor_idx[:, k]
        valid = nb >= 0
        if valid.any():
            gathered = ff[nb[valid].long()]
            out[valid] += gathered @ wf[k]
    return out.to(torch.bfloat16)

def roofline_us(N, C_in, C_out, neighbor_idx):
    total_edges = float((neighbor_idx >= 0).sum().item())
    flops = 2.0 * total_edges * C_in * C_out
    bytes_rw = (N * C_in + 27 * C_in * C_out + N * C_out + C_out) * 2.0 + N * 27 * 4.0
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
        from solution import spconv_submanifold_3d
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_n0",        0,  64,  64, False),
        ("edge_n1_center", 1,  64,  64, True),
        ("edge_n13_c128", 13, 128, 128, False),
    ]
    for ename, N, Cin, Cout, center_only in edges:
        torch.manual_seed(101 + N + Cin)
        feat = torch.randn(N, Cin, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(27, Cin, Cout, dtype=torch.bfloat16, device=dev) * 0.1
        b = torch.randn(Cout, dtype=torch.bfloat16, device=dev) * 0.1
        if center_only:
            nbr = torch.full((N, 27), -1, dtype=torch.int32, device=dev)
            nbr[:, 13] = torch.arange(N, dtype=torch.int32, device=dev)
        else:
            nbr = make_lidar_rulebook(N, 500 + N, dev)
        got = spconv_submanifold_3d(feat, w, b, nbr)
        torch.npu.synchronize()
        if N > 0:
            ref = ref_eager(feat, w, b, nbr)
            if not torch.allclose(got.float(), ref.float(), atol=3e-2, rtol=3e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": (got.float() - ref.float()).abs().max().item(),
                })
                return

    cases = [
        ("lidar_n4k_c64",   4096,  64,  64),
        ("lidar_n8k_c64",   8192,  64,  64),
        ("lidar_n8k_c128",  8192, 128,  64),
        ("lidar_n16k_c64", 16384,  64,  64),
        ("lidar_n32k_c64", 32768,  64, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, Cin, Cout) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        feat = torch.randn(N, Cin, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(27, Cin, Cout, dtype=torch.bfloat16, device=dev) * 0.1
        b = torch.randn(Cout, dtype=torch.bfloat16, device=dev) * 0.1
        nbr = make_lidar_rulebook(N, 3000 + idx, dev)
        ref = ref_eager(feat, w, b, nbr)
        got = spconv_submanifold_3d(feat, w, b, nbr)
        torch.npu.synchronize()
        if not torch.allclose(got.float(), ref.float(), atol=3e-2, rtol=3e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (got.float() - ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: spconv_submanifold_3d(feat, w, b, nbr), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(feat, w, b, nbr), warmup=2, iters=5)
        roof = roofline_us(N, Cin, Cout, nbr)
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
