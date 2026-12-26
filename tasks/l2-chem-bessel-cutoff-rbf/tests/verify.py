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
    banned = {"cdist", "cos", "norm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "rsqrt", "scaled_dot_product_attention", "sin", "sqrt", "vector_norm", "where"}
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

def ref_eager(pos, edge_index, r_cut=5.0, n_rbf=8, p=6):
    src = edge_index[0].long()
    dst = edge_index[1].long()
    diff = pos[dst] - pos[src]
    r = torch.sqrt((diff * diff).sum(dim=-1))
    u = r / r_cut
    mask = r < r_cut
    u_c = torch.where(mask, u, torch.ones_like(u))
    env = (1.0
           - 0.5 * (p + 1) * (p + 2) * (u_c ** p)
           + p * (p + 2) * (u_c ** (p + 1))
           - 0.5 * p * (p + 1) * (u_c ** (p + 2)))
    env = torch.where(mask, env, torch.zeros_like(env))
    n = torch.arange(1, n_rbf + 1, device=pos.device, dtype=torch.float32)
    pref = math.sqrt(2.0 / r_cut)
    arg = u.unsqueeze(-1) * (math.pi * n)
    r_safe = torch.where(r > 1e-7, r, torch.ones_like(r))
    bessel = torch.where(
        (r > 1e-7).unsqueeze(-1),
        pref * torch.sin(arg) / r_safe.unsqueeze(-1),
        pref * (math.pi / r_cut) * n.unsqueeze(0),
    )
    rbf = torch.where(mask.unsqueeze(-1), bessel * env.unsqueeze(-1), torch.zeros_like(bessel))
    return rbf, r

def make_mol_graph(N, E, r_cut, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    box = (max(N, 1) * 12.0) ** (1.0 / 3.0)
    blk = torch.arange(N, dtype=torch.float32) // 64
    centers = torch.rand((int(blk.max().item()) + 1 if N > 0 else 1, 3), generator=g, dtype=torch.float32) * box
    pos = centers[blk.long()] + (torch.rand((N, 3), generator=g, dtype=torch.float32) - 0.5) * (r_cut * 1.15) if N > 0 else torch.zeros((0, 3), dtype=torch.float32)
    if E == 0:
        ei = torch.zeros((2, 0), dtype=torch.int32)
    else:
        src = torch.randint(0, N, (E,), generator=g, dtype=torch.int32)
        offset = torch.randint(1, max(2, min(N, 64)), (E,), generator=g, dtype=torch.int32)
        dst = (src + offset) % N
        ei = torch.stack([src, dst], dim=0)
    return pos.to(dev).contiguous(), ei.to(dev).contiguous()

def roofline_us(N, E, n_rbf):
    bytes_rw = (N * 3 + E * 2 + E * (n_rbf + 1)) * 4.0
    flops = E * (25.0 + 18.0 * n_rbf)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=8, iters=25):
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
        from solution import bessel_cutoff_rbf
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: E=0, E=1, E=17 with r==0 and r>=r_cut
    for ename, N, E, rc, nr, p in [
        ("edge_e0", 16, 0, 5.0, 8, 6),
        ("edge_e1", 4, 1, 5.0, 8, 6),
        ("edge_e17_special", 16, 17, 5.0, 16, 5),
    ]:
        pos, ei = make_mol_graph(N, E, rc, 100 + E, dev)
        if ename == "edge_e17_special":
            ei[0, 0] = 0; ei[1, 0] = 0  # r == 0 exact limit
            pos[1] = pos[0] + torch.tensor([rc + 1.5, 0.0, 0.0], device=dev)
            ei[0, 1] = 0; ei[1, 1] = 1  # r > r_cut
        rbf_op, d_op = bessel_cutoff_rbf(pos, ei, rc, nr, p)
        torch.npu.synchronize()
        if E == 0:
            if tuple(rbf_op.shape) != (0, nr) or tuple(d_op.shape) != (0,):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            rbf_ref, d_ref = ref_eager(pos, ei, rc, nr, p)
            if not (torch.allclose(rbf_op, rbf_ref, atol=1e-4, rtol=1e-4) and torch.allclose(d_op, d_ref, atol=1e-4, rtol=1e-4)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "diff_rbf": (rbf_op - rbf_ref).abs().max().item(),
                    "diff_d": (d_op - d_ref).abs().max().item(),
                })
                return

    cases = [
        ("mol_small_e64k_rbf8",   2048,   65536, 5.0,  8, 6),
        ("mol_med_e262k_rbf8",    8192,  262144, 5.0,  8, 6),
        ("mol_large_e1m_rbf16",  32768, 1048576, 6.0, 16, 6),
        ("mol_med_e524k_rbf16",  16384,  524288, 5.5, 16, 5),
        ("mol_huge_e2m_rbf8",    65536, 2097152, 5.0,  8, 6),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, E, rc, nr, p) in enumerate(cases):
        pos, ei = make_mol_graph(N, E, rc, 2026 + idx, dev)
        rbf_ref, d_ref = ref_eager(pos, ei, rc, nr, p)
        rbf_op, d_op = bessel_cutoff_rbf(pos, ei, rc, nr, p)
        torch.npu.synchronize()
        if not (torch.allclose(rbf_op, rbf_ref, atol=1e-4, rtol=1e-4) and torch.allclose(d_op, d_ref, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff_rbf": (rbf_op - rbf_ref).abs().max().item(),
                "diff_d": (d_op - d_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: bessel_cutoff_rbf(pos, ei, rc, nr, p))
        t_eg = bench_us(lambda: ref_eager(pos, ei, rc, nr, p), warmup=5, iters=15)
        roof = roofline_us(N, E, nr)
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
