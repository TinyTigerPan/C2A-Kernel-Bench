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
    banned = {"cdist", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "round", "rsqrt", "scaled_dot_product_attention", "sqrt", "where"}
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

def ref_eager(pos, charges, sigma, epsilon, nbr_idx, box, rcut=1.0, k_rf=0.483, c_rf=1.483, coulomb_const=138.935456):
    N, M = nbr_idx.shape
    if N == 0:
        return torch.empty((0, 3), dtype=torch.float32, device=pos.device), torch.empty((0,), dtype=torch.float32, device=pos.device)
    valid = nbr_idx >= 0
    idx_safe = nbr_idx.clamp(min=0).long()
    diff = pos.unsqueeze(1) - pos[idx_safe]
    diff = diff - box.view(1, 1, 3) * torch.round(diff / box.view(1, 1, 3))
    r2 = (diff * diff).sum(dim=-1)
    in_cut = valid & (r2 < (rcut * rcut)) & (r2 > 1e-12)
    r2_safe = torch.where(in_cut, r2, torch.ones_like(r2))
    inv_r = torch.rsqrt(r2_safe)
    inv_r2 = inv_r * inv_r

    sig_ij = 0.5 * (sigma.unsqueeze(1) + sigma[idx_safe])
    eps_ij = torch.sqrt(epsilon.unsqueeze(1) * epsilon[idx_safe])
    sr2 = (sig_ij * sig_ij) * inv_r2
    sr6 = sr2 * sr2 * sr2
    sr12 = sr6 * sr6
    u_lj = 4.0 * eps_ij * (sr12 - sr6)
    f_lj = 24.0 * eps_ij * (2.0 * sr12 - sr6) * inv_r2

    qq = coulomb_const * charges.unsqueeze(1) * charges[idx_safe]
    u_coul = qq * (inv_r + k_rf * r2_safe - c_rf)
    f_coul = qq * (inv_r * inv_r2 - 2.0 * k_rf)

    m_f = in_cut.float()
    u_tot = (u_lj + u_coul) * m_f
    f_tot = (f_lj + f_coul) * m_f
    forces = (f_tot.unsqueeze(-1) * diff).sum(dim=1)
    energy = 0.5 * u_tot.sum(dim=1)
    return forces, energy

def make_md_system(N, max_nbr, rcut, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if N == 0:
        return (
            torch.zeros((0, 3), device=dev), torch.zeros((0,), device=dev),
            torch.zeros((0,), device=dev), torch.zeros((0,), device=dev),
            torch.zeros((0, max_nbr), dtype=torch.int32, device=dev),
            torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32, device=dev),
        )
    side = int(math.ceil(N ** (1.0 / 3.0)))
    spacing = 0.34
    L = side * spacing
    ids = torch.arange(N)
    gx = (ids % side).float()
    gy = ((ids // side) % side).float()
    gz = (ids // (side * side)).float()
    jitter = (torch.rand((N, 3), generator=g) - 0.5) * 0.04
    pos = ((torch.stack([gx, gy, gz], dim=-1) + 0.5) * spacing + jitter) % L
    charges = (torch.rand((N,), generator=g) - 0.5) * 1.2
    charges = charges - charges.mean()
    sigma = torch.rand((N,), generator=g) * 0.08 + 0.28
    epsilon = torch.rand((N,), generator=g) * 0.6 + 0.2
    nbr = torch.full((N, max_nbr), -1, dtype=torch.int32)
    offs = []
    for dz in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0 and dz == 0: continue
                offs.append((dx, dy, dz))
    for dz in (-3, 3):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                offs.append((dx, dy, dz))
    k_fill = min(max_nbr, len(offs), max(0, N - 1))
    gx_i = (ids % side); gy_i = ((ids // side) % side); gz_i = (ids // (side * side))
    for m in range(k_fill):
        odx, ody, odz = offs[m]
        nx = (gx_i + odx) % side; ny = (gy_i + ody) % side; nz = (gz_i + odz) % side
        cand = nx + ny * side + nz * side * side
        valid = (cand < N) & (cand != ids)
        nbr[:, m] = torch.where(valid, cand.to(torch.int32), torch.full_like(cand, -1, dtype=torch.int32))
    box = torch.tensor([L, L, L], dtype=torch.float32)
    return (
        pos.to(dev).contiguous(), charges.to(dev).contiguous(),
        sigma.to(dev).contiguous(), epsilon.to(dev).contiguous(),
        nbr.to(dev).contiguous(), box.to(dev).contiguous(),
    )

def roofline_us(N, max_nbr):
    bytes_rw = (N * 6 + N * max_nbr + N * 4) * 4.0
    flops = N * max_nbr * 46.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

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
        from solution import lj_coulomb_force
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, N, M in [
        ("edge_n0", 0, 16),
        ("edge_n1_empty_nbr", 1, 16),
        ("edge_n13_nbr19", 13, 19),
    ]:
        pos, q, sig, eps, nbr, box = make_md_system(N, M, 1.0, 101 + N, dev)
        f_op, e_op = lj_coulomb_force(pos, q, sig, eps, nbr, box)
        torch.npu.synchronize()
        if N == 0:
            if tuple(f_op.shape) != (0, 3) or tuple(e_op.shape) != (0,):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            f_ref, e_ref = ref_eager(pos, q, sig, eps, nbr, box)
            if not (torch.allclose(f_op, f_ref, atol=2e-2, rtol=2e-3) and torch.allclose(e_op, e_ref, atol=5e-3, rtol=2e-3)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "df": (f_op - f_ref).abs().max().item(), "de": (e_op - e_ref).abs().max().item(),
                })
                return

    cases = [
        ("md_water_4k_nbr64",   4096,  64),
        ("md_prot_8k_nbr96",    8192,  96),
        ("md_solv_16k_nbr128", 16384, 128),
        ("md_prot_12k_nbr128", 12288, 128),
        ("md_large_32k_nbr96", 32768,  96),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, M) in enumerate(cases):
        pos, q, sig, eps, nbr, box = make_md_system(N, M, 1.0, 2026 + idx, dev)
        f_ref, e_ref = ref_eager(pos, q, sig, eps, nbr, box)
        f_op, e_op = lj_coulomb_force(pos, q, sig, eps, nbr, box)
        torch.npu.synchronize()
        if not (torch.allclose(f_op, f_ref, atol=2e-2, rtol=2e-3) and torch.allclose(e_op, e_ref, atol=5e-3, rtol=2e-3)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "df": (f_op - f_ref).abs().max().item(), "de": (e_op - e_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: lj_coulomb_force(pos, q, sig, eps, nbr, box))
        t_eg = bench_us(lambda: ref_eager(pos, q, sig, eps, nbr, box), warmup=4, iters=12)
        roof = roofline_us(N, M)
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
