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
    banned = {"bmm", "einsum", "exp", "log", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "rsqrt", "scaled_dot_product_attention", "sqrt", "sum", "where"}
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

def make_sph_inputs(N, K, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, rho0, c0, gamma_eos, alpha_visc = 0.25, 1000.0, 20.0, 7.0, 0.05
    side = max(2, int(round(max(N, 1) ** (1.0 / 3.0))))
    spacing = 0.14
    idx = torch.arange(N)
    gx = (idx % side).float()
    gy = ((idx // side) % side).float()
    gz = (idx // (side * side)).float()
    pos_cpu = torch.stack([gx, gy, gz], dim=-1) * spacing + torch.randn((N, 3), generator=g) * 0.02
    vel_cpu = torch.randn((N, 3), generator=g) * 1.5
    mass_cpu = torch.full((N,), rho0 * (spacing ** 3), dtype=torch.float32) * (0.95 + 0.1 * torch.rand((N,), generator=g))
    nbr_cpu = torch.full((N, K), -1, dtype=torch.int32)
    if N > 1:
        offsets = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0: continue
                    offsets.append(dz * side * side + dy * side + dx)
        for dz in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    if abs(dx) <= 1 and abs(dy) <= 1 and abs(dz) <= 1: continue
                    offsets.append(dz * side * side + dy * side + dx)
        offsets = offsets[:K]
        for k, off in enumerate(offsets):
            cand = idx + off
            valid = (cand >= 0) & (cand < N)
            nbr_cpu[:, k] = torch.where(valid, cand.to(torch.int32), torch.tensor(-1, dtype=torch.int32))
        drop = torch.rand((N, K), generator=g) < 0.1
        nbr_cpu = torch.where(drop, torch.tensor(-1, dtype=torch.int32), nbr_cpu)
    return (
        pos_cpu.to(dev).contiguous(), vel_cpu.to(dev).contiguous(),
        mass_cpu.to(dev).contiguous(), nbr_cpu.to(dev).contiguous(),
        h, rho0, c0, gamma_eos, alpha_visc,
    )

def ref_eager(pos, vel, mass, nbr_idx, h, rho0, c0, gamma_eos, alpha_visc):
    N = pos.shape[0]
    if N == 0:
        return (
            torch.empty((0,), dtype=torch.float32, device=pos.device),
            torch.empty((0, 3), dtype=torch.float32, device=pos.device),
        )
    alpha_d = 21.0 / (16.0 * math.pi * (h ** 3))
    inv_h = 1.0 / h
    grad_coeff = -5.0 * alpha_d * inv_h * inv_h
    eps_r2 = 0.01 * h * h
    self_idx = torch.arange(N, device=pos.device, dtype=torch.int32).unsqueeze(1)
    valid = (nbr_idx >= 0) & (nbr_idx != self_idx)
    safe_j = nbr_idx.clamp(min=0).long()
    dr = pos.unsqueeze(1) - pos[safe_j]
    r2 = (dr * dr).sum(dim=-1)
    r = torch.sqrt(r2)
    q = r * inv_h
    in_cut = valid & (q < 2.0)
    t = (1.0 - 0.5 * q).clamp(min=0.0)
    w = alpha_d * (t ** 4) * (2.0 * q + 1.0)
    m_j = mass[safe_j]
    rho = mass * alpha_d + (torch.where(in_cut, m_j * w, torch.zeros_like(w))).sum(dim=-1)
    ratio = (rho / rho0).clamp(min=1e-6)
    B_eos = (rho0 * c0 * c0) / gamma_eos
    P = B_eos * (torch.exp(gamma_eos * torch.log(ratio)) - 1.0)
    pr2 = P / (rho * rho)
    dv = vel.unsqueeze(1) - vel[safe_j]
    vdotr = (dv * dr).sum(dim=-1)
    mu_ij = (h * vdotr) / (r2 + eps_r2)
    rho_bar = 0.5 * (rho.unsqueeze(1) + rho[safe_j])
    pi_ij = torch.where(vdotr < 0.0, (-alpha_visc * c0 * mu_ij) / rho_bar, torch.zeros_like(vdotr))
    gfac = grad_coeff * (t ** 3)
    f = -m_j * (pr2.unsqueeze(1) + pr2[safe_j] + pi_ij) * gfac
    f = torch.where(in_cut, f, torch.zeros_like(f))
    accel = (f.unsqueeze(-1) * dr).sum(dim=1)
    return rho, accel

def roofline_us(N, K):
    bytes_rw = (N * (3 + 3 + 1 + K + 1 + 3 + 2)) * 4.0
    flops = N * (K * 48.0 + 16.0)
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
        from solution import sph_fluid_wendland_c2
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, N, K in [
        ("edge_n0", 0, 32),
        ("edge_n1_k4", 1, 4),
        ("edge_n17_k5", 17, 5),
        ("edge_n133_k32", 133, 32),
    ]:
        inps = make_sph_inputs(N, K, 101 + N + K, dev)
        rho_o, acc_o = sph_fluid_wendland_c2(*inps)
        torch.npu.synchronize()
        if N == 0:
            if tuple(rho_o.shape) != (0,) or tuple(acc_o.shape) != (0, 3):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            rho_r, acc_r = ref_eager(*inps)
            if not (torch.allclose(rho_o, rho_r, atol=1e-3, rtol=1e-4) and torch.allclose(acc_o, acc_r, atol=1e-3, rtol=1e-4)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "d_rho": (rho_o - rho_r).abs().max().item(),
                    "d_acc": (acc_o - acc_r).abs().max().item(),
                })
                return

    cases = [
        ("sph_n4k_k32",   4096, 32),
        ("sph_n8k_k32",   8192, 32),
        ("sph_n16k_k32", 16384, 32),
        ("sph_n16k_k64", 16384, 64),
        ("sph_n32k_k64", 32768, 64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, K) in enumerate(cases):
        inps = make_sph_inputs(N, K, 2326 + idx, dev)
        rho_r, acc_r = ref_eager(*inps)
        rho_o, acc_o = sph_fluid_wendland_c2(*inps)
        torch.npu.synchronize()
        if not (torch.allclose(rho_o, rho_r, atol=1e-3, rtol=1e-4) and torch.allclose(acc_o, acc_r, atol=1e-3, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "d_rho": (rho_o - rho_r).abs().max().item(),
                "d_acc": (acc_o - acc_r).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: sph_fluid_wendland_c2(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(N, K)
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
