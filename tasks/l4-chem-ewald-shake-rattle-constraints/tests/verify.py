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
    banned = {"bmm", "clamp", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "solve", "sum"}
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

def make_shake_inputs(B, M, n_iters, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.tensor([
        [ 0.0,  0.0,  0.0],
        [ 1.0,  0.0,  0.0],
        [ 0.5,  0.8660254, 0.0],
        [ 0.5,  0.2886751, 0.8164966],
    ], dtype=torch.float32)
    shift = torch.randn((B, 1, 3), generator=g) * 5.0
    jitter = torch.randn((B, 4, 3), generator=g) * 0.04
    pos_old = (base.unsqueeze(0) + shift + jitter).to(dev).contiguous()
    step = torch.randn((B, 4, 3), generator=g) * 0.06
    pos_unc = (pos_old + step.to(dev)).contiguous()
    inv_mass = (torch.rand((B, 4), generator=g) * 0.8 + 0.2).to(dev).contiguous()
    if M == 3:
        pairs = [[0, 1], [0, 2], [0, 3]]
    else:
        pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    bond_pairs = torch.tensor(pairs, dtype=torch.int32, device=dev).contiguous()
    d2_list = []
    for a, b in pairs:
        diff = pos_old[:, a, :] - pos_old[:, b, :]
        d2_list.append((diff * diff).sum(dim=-1))
    bond_len_sq = torch.stack(d2_list, dim=-1).contiguous()
    return pos_old, pos_unc, inv_mass, bond_pairs, bond_len_sq, n_iters

def ref_eager(pos_old, pos_unc, inv_mass, bond_pairs, bond_len_sq, n_iters):
    B = pos_old.shape[0]
    if B == 0:
        return torch.empty((0, 4, 3), dtype=torch.float32, device=pos_old.device)
    r = pos_unc.clone()
    pairs = bond_pairs.cpu().tolist()
    r_old = [pos_old[:, a, :] - pos_old[:, b, :] for a, b in pairs]
    for _ in range(n_iters):
        for k, (a, b) in enumerate(pairs):
            dr = r[:, a, :] - r[:, b, :]
            diff = bond_len_sq[:, k] - (dr * dr).sum(dim=-1)
            dot = (dr * r_old[k]).sum(dim=-1).clamp(min=1e-6)
            im_a = inv_mass[:, a]
            im_b = inv_mass[:, b]
            lam = diff / (2.0 * (im_a + im_b) * dot)
            r[:, a, :] = r[:, a, :] + (lam * im_a).unsqueeze(-1) * r_old[k]
            r[:, b, :] = r[:, b, :] - (lam * im_b).unsqueeze(-1) * r_old[k]
    return r

def roofline_us(B, M, n_iters):
    bytes_rw = (B * (12 + 12 + 4 + M + 12) + M * 2) * 4.0
    flops = B * (M * 3.0 + n_iters * M * 24.0)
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
        from solution import shake_bond_constraints
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, M, nit in [
        ("edge_b0", 0, 6, 10),
        ("edge_b1_i0", 1, 6, 0),
        ("edge_b19_m3", 19, 3, 10),
        ("edge_b257_m6", 257, 6, 12),
    ]:
        inps = make_shake_inputs(B, M, nit, 101 + B + M, dev)
        y_op = shake_bond_constraints(*inps)
        torch.npu.synchronize()
        if B == 0:
            if tuple(y_op.shape) != (0, 4, 3):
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
        ("shake_b4k_m6_i10",   4096, 6, 10),
        ("shake_b16k_m6_i12", 16384, 6, 12),
        ("shake_b32k_m6_i15", 32768, 6, 15),
        ("shake_b65k_m3_i15", 65536, 3, 15),
        ("shake_b65k_m6_i15", 65536, 6, 15),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, M, nit) in enumerate(cases):
        inps = make_shake_inputs(B, M, nit, 2226 + idx, dev)
        y_ref = ref_eager(*inps)
        y_op = shake_bond_constraints(*inps)
        torch.npu.synchronize()
        if not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (y_op - y_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: shake_bond_constraints(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=2, iters=6)
        roof = roofline_us(B, M, nit)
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
