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
    banned = {"cos", "gather", "grid_sample", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sin", "sqrt", "where"}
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

def make_sar_inputs(H, W, N_pulses, N_range, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pulses_re = torch.randn((N_pulses, N_range), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(N_pulses))
    pulses_im = torch.randn((N_pulses, N_range), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(N_pulses))
    t = torch.linspace(-60.0, 60.0, N_pulses)
    plat_pos = torch.stack([
        t,
        torch.full_like(t, -120.0) + 2.0 * torch.sin(t * 0.05),
        torch.full_like(t, 80.0) + 1.0 * torch.cos(t * 0.05),
    ], dim=1)
    xs = torch.linspace(-30.0, 30.0, W)
    ys = torch.linspace(-30.0, 30.0, H)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    r0 = 100.0
    dr = 140.0 / float(N_range)
    k_phase = 2.0
    return (
        pulses_re.to(dev).contiguous(), pulses_im.to(dev).contiguous(),
        plat_pos.to(dev).contiguous(), xx.to(dev).contiguous(), yy.to(dev).contiguous(),
        r0, dr, k_phase,
    )

def ref_eager(pulses_re, pulses_im, plat_pos, img_x, img_y, r0, dr, k_phase):
    H, W = img_x.shape
    N_pulses, N_range = pulses_re.shape
    x = img_x.reshape(-1)
    y = img_y.reshape(-1)
    acc_re = torch.zeros_like(x)
    acc_im = torch.zeros_like(x)
    inv_dr = 1.0 / dr
    max_u = float(N_range - 1)
    chunk = 32
    for p0 in range(0, N_pulses, chunk):
        p1 = min(p0 + chunk, N_pulses)
        px = plat_pos[p0:p1, 0:1]; py = plat_pos[p0:p1, 1:2]; pz = plat_pos[p0:p1, 2:3]
        R = torch.sqrt((x.unsqueeze(0) - px) ** 2 + (y.unsqueeze(0) - py) ** 2 + pz ** 2)
        u = (R - r0) * inv_dr
        valid = (u >= 0.0) & (u < max_u)
        idx = torch.floor(u).to(torch.long).clamp(0, N_range - 2)
        frac = u - idx.to(torch.float32)
        pr = pulses_re[p0:p1]; pi = pulses_im[p0:p1]
        s_re = torch.gather(pr, 1, idx) * (1.0 - frac) + torch.gather(pr, 1, idx + 1) * frac
        s_im = torch.gather(pi, 1, idx) * (1.0 - frac) + torch.gather(pi, 1, idx + 1) * frac
        s_re = torch.where(valid, s_re, torch.zeros_like(s_re))
        s_im = torch.where(valid, s_im, torch.zeros_like(s_im))
        phi = k_phase * R
        c = torch.cos(phi); s = torch.sin(phi)
        acc_re = acc_re + (s_re * c - s_im * s).sum(dim=0)
        acc_im = acc_im + (s_re * s + s_im * c).sum(dim=0)
    return acc_re.view(H, W), acc_im.view(H, W)

def roofline_us(H, W, N_pulses, N_range):
    bytes_rw = (2 * N_pulses * N_range + 3 * N_pulses + 4 * H * W) * 4.0
    flops = H * W * N_pulses * 45.0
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
        from solution import sar_backprojection
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, H, W, Np, Nr, r0_ovr in [
        ("edge_8x8_p16_r64",    8,  8, 16,  64, 100.0),
        ("edge_13x17_oob",     13, 17, 24,  64, 145.0),
    ]:
        pr, pi, pos, ix, iy, r0, dr, kp = make_sar_inputs(H, W, Np, Nr, 101 + H + W, dev)
        r0 = r0_ovr
        rr, ri = ref_eager(pr, pi, pos, ix, iy, r0, dr, kp)
        orr, ori = sar_backprojection(pr, pi, pos, ix, iy, r0, dr, kp)
        torch.npu.synchronize()
        if not (torch.allclose(orr, rr, atol=1e-3, rtol=1e-3) and torch.allclose(ori, ri, atol=1e-3, rtol=1e-3)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "dr": (orr - rr).abs().max().item(), "di": (ori - ri).abs().max().item(),
            })
            return

    cases = [
        ("sar_64x64_p128_r512",    64,  64, 128,  512),
        ("sar_128x128_p256_r512", 128, 128, 256,  512),
        ("sar_128x128_p512_r1024",128, 128, 512, 1024),
        ("sar_192x192_p384_r1024",192, 192, 384, 1024),
        ("sar_256x256_p512_r1024",256, 256, 512, 1024),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, H, W, Np, Nr) in enumerate(cases):
        inp = make_sar_inputs(H, W, Np, Nr, 5056 + idx, dev)
        rr, ri = ref_eager(*inp)
        orr, ori = sar_backprojection(*inp)
        torch.npu.synchronize()
        if not (torch.allclose(orr, rr, atol=1e-3, rtol=1e-3) and torch.allclose(ori, ri, atol=1e-3, rtol=1e-3)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "dr": (orr - rr).abs().max().item(), "di": (ori - ri).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: sar_backprojection(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(H, W, Np, Nr)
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
