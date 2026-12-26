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
    banned = {"bmm", "einsum", "gather", "grid_sample", "index_select", "interpolate", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention"}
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

def ref_eager(vol_re, vol_im, rot_mats, ctf, kb_alpha=4.0):
    B = rot_mats.size(0)
    D = vol_re.size(0)
    S = ctf.size(1)
    dev = vol_re.device
    coords = torch.arange(S, dtype=torch.float32, device=dev) - 0.5 * S
    fv, fu = torch.meshgrid(coords, coords, indexing="ij")
    px = rot_mats[:, 0, 0].view(B, 1, 1) * fu + rot_mats[:, 0, 1].view(B, 1, 1) * fv + 0.5 * D
    py = rot_mats[:, 1, 0].view(B, 1, 1) * fu + rot_mats[:, 1, 1].view(B, 1, 1) * fv + 0.5 * D
    pz = rot_mats[:, 2, 0].view(B, 1, 1) * fu + rot_mats[:, 2, 1].view(B, 1, 1) * fv + 0.5 * D
    ix0 = torch.floor(px + 0.5).long()
    iy0 = torch.floor(py + 0.5).long()
    iz0 = torch.floor(pz + 0.5).long()

    a2 = kb_alpha * kb_alpha
    denom = a2 * (0.25 + a2 * (1.0/64.0 + a2 * (1.0/2304.0)))
    def kb1d(delta):
        r = delta / 1.5
        arg = torch.clamp(1.0 - r * r, min=0.0)
        t2 = a2 * arg
        return (t2 * (0.25 + t2 * (1.0/64.0 + t2 * (1.0/2304.0)))) / denom

    acc_re = torch.zeros((B, S, S), dtype=torch.float32, device=dev)
    acc_im = torch.zeros((B, S, S), dtype=torch.float32, device=dev)
    v_re_flat = vol_re.reshape(-1)
    v_im_flat = vol_im.reshape(-1)
    for dz in (-1, 0, 1):
        gz = iz0 + dz
        mz = (gz >= 0) & (gz < D)
        wz = kb1d(pz - gz.float())
        gz_c = gz.clamp(0, D - 1)
        for dy in (-1, 0, 1):
            gy = iy0 + dy
            mzy = mz & (gy >= 0) & (gy < D)
            wzy = wz * kb1d(py - gy.float())
            gy_c = gy.clamp(0, D - 1)
            for dx in (-1, 0, 1):
                gx = ix0 + dx
                m = mzy & (gx >= 0) & (gx < D)
                w = wzy * kb1d(px - gx.float()) * m.float()
                gx_c = gx.clamp(0, D - 1)
                flat = (gz_c * D + gy_c) * D + gx_c
                acc_re = acc_re + w * v_re_flat[flat]
                acc_im = acc_im + w * v_im_flat[flat]
    return acc_re * ctf, acc_im * ctf

def make_inputs(B, D, S, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    vol_re = (torch.randn((D, D, D), generator=g) * 0.5).to(dev).contiguous()
    vol_im = (torch.randn((D, D, D), generator=g) * 0.5).to(dev).contiguous()
    A = torch.randn((B, 3, 3), generator=g)
    rot_mats, _ = torch.linalg.qr(A)
    rot_mats = rot_mats.to(dev).contiguous()
    ctf = (torch.randn((B, S, S), generator=g) * 0.5).to(dev).contiguous()
    return vol_re, vol_im, rot_mats, ctf

def roofline_us(B, D, S):
    pixels = B * S * S
    bytes_rw = (2.0 * D * D * D + B * 9.0 + 3.0 * pixels) * 4.0
    flops = pixels * 196.0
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
        from solution import cryoem_fourier_slice_insert
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, D, S, alpha in [
        ("edge_b2_d16_s16", 2, 16, 16, 4.0),
        ("edge_b3_d32_s19", 3, 32, 19, 3.5),
    ]:
        inp = make_inputs(B, D, S, 101 + D + S, dev)
        r_re, r_im = ref_eager(*inp, alpha)
        s_re, s_im = cryoem_fourier_slice_insert(*inp, alpha)
        torch.npu.synchronize()
        if not (torch.allclose(s_re, r_re, atol=1e-4, rtol=1e-4)
                and torch.allclose(s_im, r_im, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "diff_re": (s_re - r_re).abs().max().item(),
                "diff_im": (s_im - r_im).abs().max().item(),
            })
            return

    cases = [
        ("cryoem_b64_d64_s64",     64,  64,  64),
        ("cryoem_b256_d64_s64",   256,  64,  64),
        ("cryoem_b128_d128_s128", 128, 128, 128),
        ("cryoem_b512_d64_s64",   512,  64,  64),
        ("cryoem_b256_d128_s128", 256, 128, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, D, S) in enumerate(cases):
        inp = make_inputs(B, D, S, 6026 + idx, dev)
        r_re, r_im = ref_eager(*inp, 4.0)
        s_re, s_im = cryoem_fourier_slice_insert(*inp, 4.0)
        torch.npu.synchronize()
        if not (torch.allclose(s_re, r_re, atol=1e-4, rtol=1e-4)
                and torch.allclose(s_im, r_im, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff_re": (s_re - r_re).abs().max().item(),
                "diff_im": (s_im - r_im).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: cryoem_fourier_slice_insert(*inp, 4.0))
        t_eg = bench_us(lambda: ref_eager(*inp, 4.0), warmup=2, iters=5)
        roof = roofline_us(B, D, S)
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
