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
    banned = {"bmm", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "prod", "scaled_dot_product_attention", "sum", "tensordot"}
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

def build_mace_cg_tables(dev):
    inv_s3 = 1.0 / math.sqrt(3.0)
    inv_s5 = 1.0 / math.sqrt(5.0)
    cg2_idx, cg2_path, cg2_val = [], [], []
    cg2_idx.append([0, 0]); cg2_path.append(0); cg2_val.append(1.0)
    for m in (1, 2, 3):
        cg2_idx.append([m, m]); cg2_path.append(1); cg2_val.append(inv_s3)
    for m in (4, 5, 6, 7, 8):
        cg2_idx.append([m, m]); cg2_path.append(2); cg2_val.append(inv_s5)

    cg3_idx, cg3_path, cg3_val = [], [], []
    cg3_idx.append([0, 0, 0]); cg3_path.append(0); cg3_val.append(1.0)
    for m in (1, 2, 3):
        cg3_idx.append([0, m, m]); cg3_path.append(1); cg3_val.append(inv_s3)
    for m in (4, 5, 6, 7, 8):
        cg3_idx.append([0, m, m]); cg3_path.append(2); cg3_val.append(inv_s5)
    cg_112 = [
        (1, 1, 6, -0.408248290464), (1, 1, 8, -0.707106781187),
        (1, 2, 5,  0.707106781187), (1, 3, 4,  0.707106781187),
        (2, 1, 5,  0.707106781187), (2, 2, 6,  0.816496580928),
        (2, 3, 7,  0.707106781187), (3, 1, 4,  0.707106781187),
        (3, 2, 7,  0.707106781187), (3, 3, 6, -0.408248290464),
        (3, 3, 8,  0.707106781187),
    ]
    for m1, m2, m3, v in cg_112:
        cg3_idx.append([m1, m2, m3]); cg3_path.append(3); cg3_val.append(v * inv_s5)
    cg_222 = [
        (4, 4, 6,  0.534522483825), (4, 5, 7, -0.462910049886),
        (4, 6, 4,  0.534522483825), (4, 7, 5, -0.462910049886),
        (5, 4, 7, -0.462910049886), (5, 5, 6, -0.267261241912),
        (5, 5, 8,  0.462910049886), (5, 6, 5, -0.267261241912),
        (5, 7, 4, -0.462910049886), (5, 8, 5,  0.462910049886),
        (6, 4, 4,  0.534522483825), (6, 5, 5, -0.267261241912),
        (6, 6, 6, -0.534522483825), (6, 7, 7, -0.267261241912),
        (6, 8, 8,  0.534522483825), (7, 4, 5, -0.462910049886),
        (7, 5, 4, -0.462910049886), (7, 6, 7, -0.267261241912),
        (7, 7, 6, -0.267261241912), (7, 7, 8, -0.462910049886),
        (7, 8, 7, -0.462910049886), (8, 5, 5,  0.462910049886),
        (8, 6, 8,  0.534522483825), (8, 7, 7, -0.462910049886),
        (8, 8, 6,  0.534522483825),
    ]
    for m1, m2, m3, v in cg_222:
        cg3_idx.append([m1, m2, m3]); cg3_path.append(4); cg3_val.append(v * inv_s5)
    return (
        torch.tensor(cg3_idx, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg3_path, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg3_val, dtype=torch.float32, device=dev).contiguous(),
        torch.tensor(cg2_idx, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg2_path, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg2_val, dtype=torch.float32, device=dev).contiguous(),
    )

def make_mace_inputs(N, C, seed, dev):
    S, K3, K2 = 4, 5, 3
    g = torch.Generator(device="cpu").manual_seed(seed)
    node_feats = (torch.randn((N, C, 9), generator=g) * 0.4).to(dev).contiguous()
    node_species = torch.randint(0, S, (N,), generator=g, dtype=torch.int32).to(dev).contiguous()
    w3 = (torch.randn((S, K3, C), generator=g) * 0.25).to(dev).contiguous()
    w2 = (torch.randn((S, K2, C), generator=g) * 0.25).to(dev).contiguous()
    w1 = (torch.randn((S, C), generator=g) * 0.25).to(dev).contiguous()
    return (node_feats, node_species, w3, w2, w1) + build_mace_cg_tables(dev)

def ref_eager(node_feats, node_species, w3, w2, w1, cg3_idx, cg3_path, cg3_val, cg2_idx, cg2_path, cg2_val):
    N, C, _ = node_feats.shape
    if N == 0:
        return torch.empty((0, C), dtype=torch.float32, device=node_feats.device)
    sp = node_species.long()
    out = w1[sp] * node_feats[:, :, 0]
    a2_1 = node_feats[:, :, cg2_idx[:, 0].long()]
    a2_2 = node_feats[:, :, cg2_idx[:, 1].long()]
    w2_sel = w2[sp][:, cg2_path.long(), :].permute(0, 2, 1)
    out = out + (a2_1 * a2_2 * w2_sel * cg2_val.view(1, 1, -1)).sum(dim=-1)
    a3_1 = node_feats[:, :, cg3_idx[:, 0].long()]
    a3_2 = node_feats[:, :, cg3_idx[:, 1].long()]
    a3_3 = node_feats[:, :, cg3_idx[:, 2].long()]
    w3_sel = w3[sp][:, cg3_path.long(), :].permute(0, 2, 1)
    out = out + (a3_1 * a3_2 * a3_3 * w3_sel * cg3_val.view(1, 1, -1)).sum(dim=-1)
    return out

def roofline_us(N, C, S=4, K3=5, K2=3, P3=45, P2=9):
    bytes_rw = (N * C * 9 + N * C + N + S * (K3 + K2 + 1) * C + P3 * 5 + P2 * 4) * 4.0
    flops = N * C * (P3 * 4 + K3 * 2 + P2 * 3 + K2 * 2 + 2.0)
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
        from solution import mace_symmetric_contraction
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, N, C in [
        ("edge_n0_c64", 0, 64),
        ("edge_n1_c64", 1, 64),
        ("edge_n7_c64", 7, 64),
        ("edge_n13_c128", 13, 128),
    ]:
        inps = make_mace_inputs(N, C, 101 + N + C, dev)
        y_op = mace_symmetric_contraction(*inps)
        torch.npu.synchronize()
        if N == 0:
            if tuple(y_op.shape) != (0, C):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            y_ref = ref_eager(*inps)
            if not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "diff": (y_op - y_ref).abs().max().item(),
                })
                return

    cases = [
        ("mace_sym_n512_c64",   512,  64),
        ("mace_sym_n1024_c128", 1024, 128),
        ("mace_sym_n2048_c128", 2048, 128),
        ("mace_sym_n4096_c64",  4096,  64),
        ("mace_sym_n4096_c128", 4096, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, C) in enumerate(cases):
        inps = make_mace_inputs(N, C, 2026 + idx, dev)
        y_ref = ref_eager(*inps)
        y_op = mace_symmetric_contraction(*inps)
        torch.npu.synchronize()
        if not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (y_op - y_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: mace_symmetric_contraction(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(N, C)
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
