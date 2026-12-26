import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_PEAK_FLOPS = 19.6e12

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
    banned = {"bmm", "ceil", "einsum", "inv", "inverse", "linalg", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rsqrt", "scaled_dot_product_attention", "sqrt"}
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

def make_inputs(C, N, W, H, dev, seed=42):
    torch.manual_seed(seed)
    means = torch.randn(N, 3, dtype=torch.float32, device=dev) * 2.0
    means[:, 2] = torch.rand(N, dtype=torch.float32, device=dev) * 8.0 + 1.5
    if N >= 20:
        means[:N // 20, 2] = -1.0
    quats = torch.randn(N, 4, dtype=torch.float32, device=dev)
    scales = torch.rand(N, 3, dtype=torch.float32, device=dev) * 0.08 + 0.01
    viewmats = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).repeat(C, 1, 1)
    for c in range(C):
        ang = 0.1 * c
        ca, sa = math.cos(ang), math.sin(ang)
        viewmats[c, 0, 0] = ca; viewmats[c, 0, 2] = sa
        viewmats[c, 2, 0] = -sa; viewmats[c, 2, 2] = ca
        viewmats[c, 0, 3] = 0.2 * c
    Ks = torch.zeros(C, 3, 3, dtype=torch.float32, device=dev)
    Ks[:, 0, 0] = W * 0.8; Ks[:, 1, 1] = W * 0.8
    Ks[:, 0, 2] = W * 0.5; Ks[:, 1, 2] = H * 0.5; Ks[:, 2, 2] = 1.0
    return means, quats, scales, viewmats, Ks

def ref_eager(means, quats, scales, viewmats, Ks, W, H, eps2d=0.3, near_p=0.01, far_p=1e10, radius_clip=0.0):
    C, N = viewmats.size(0), means.size(0)
    if N == 0:
        dev = means.device
        return (
            torch.empty(C, 0, 2, dtype=torch.int32, device=dev),
            torch.empty(C, 0, 2, dtype=torch.float32, device=dev),
            torch.empty(C, 0, dtype=torch.float32, device=dev),
            torch.empty(C, 0, 3, dtype=torch.float32, device=dev),
            torch.empty(C, 0, dtype=torch.float32, device=dev),
        )
    R = viewmats[:, :3, :3]
    t = viewmats[:, :3, 3]
    mean_c = torch.einsum("cij,nj->cni", R, means) + t.unsqueeze(1)
    q = quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Rq = torch.stack([
        torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)], dim=-1),
        torch.stack([2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)], dim=-1),
        torch.stack([2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)], dim=-1),
    ], dim=-2)
    M = Rq * scales.unsqueeze(-2)
    cov3d = M @ M.transpose(-1, -2)
    cov_c = torch.einsum("cij,njk,clk->cnil", R, cov3d, R)
    fx = Ks[:, 0, 0].unsqueeze(1); fy = Ks[:, 1, 1].unsqueeze(1)
    cx = Ks[:, 0, 2].unsqueeze(1); cy = Ks[:, 1, 2].unsqueeze(1)
    xc, yc, zc = mean_c[..., 0], mean_c[..., 1], mean_c[..., 2]
    zc_safe = zc.clamp(min=1e-6)
    rz = 1.0 / zc_safe; rz2 = rz * rz
    tan_fx = 0.5 * W / fx; tan_fy = 0.5 * H / fy
    tx = zc_safe * (xc * rz).clamp(min=-(cx/fx + 0.3*tan_fx), max=((W-cx)/fx + 0.3*tan_fx))
    ty = zc_safe * (yc * rz).clamp(min=-(cy/fy + 0.3*tan_fy), max=((H-cy)/fy + 0.3*tan_fy))
    j00 = fx * rz; j02 = -fx * tx * rz2
    j11 = fy * rz; j12 = -fy * ty * rz2
    v00, v01, v02 = cov_c[..., 0, 0], cov_c[..., 0, 1], cov_c[..., 0, 2]
    v11, v12, v22 = cov_c[..., 1, 1], cov_c[..., 1, 2], cov_c[..., 2, 2]
    c00 = j00*(j00*v00 + j02*v02) + j02*(j00*v02 + j02*v22)
    c01 = j00*(j11*v01 + j12*v02) + j02*(j11*v12 + j12*v22)
    c11 = j11*(j11*v11 + j12*v12) + j12*(j11*v12 + j12*v22)
    det_orig = c00 * c11 - c01 * c01
    c00 = c00 + eps2d; c11 = c11 + eps2d
    det_blur = c00 * c11 - c01 * c01
    comp = torch.sqrt((det_orig / det_blur.clamp(min=1e-12)).clamp(min=0.005*0.005))
    inv_det = 1.0 / det_blur.clamp(min=1e-12)
    m2x = fx * xc * rz + cx; m2y = fy * yc * rz + cy
    rx = torch.ceil(3.33 * torch.sqrt(c00.clamp(min=0.0)))
    ry = torch.ceil(3.33 * torch.sqrt(c11.clamp(min=0.0)))
    valid = (zc >= near_p) & (zc <= far_p) & (det_blur > 0.0) & ~((rx <= radius_clip) & (ry <= radius_clip)) &             (m2x + rx > 0.0) & (m2x - rx < W) & (m2y + ry > 0.0) & (m2y - ry < H)
    vf = valid.float()
    radii = torch.stack([rx, ry], dim=-1).to(torch.int32) * valid.unsqueeze(-1).to(torch.int32)
    means2d = torch.stack([m2x, m2y], dim=-1) * vf.unsqueeze(-1)
    depths = zc * vf
    conics = torch.stack([c11*inv_det, -c01*inv_det, c00*inv_det], dim=-1) * vf.unsqueeze(-1)
    comps = comp * vf
    return radii, means2d, depths, conics, comps

def check_outputs(got, ref):
    names = ("radii", "means2d", "depths", "conics", "comps")
    if not isinstance(got, (tuple, list)) or len(got) != 5:
        got_len = len(got) if isinstance(got, (tuple, list)) else type(got).__name__
        return False, f"expected 5-tuple of tensors, got {got_len}"
    for i, nm in enumerate(names):
        g, r = got[i], ref[i]
        if not isinstance(g, torch.Tensor):
            return False, f"{nm}: expected Tensor, got {type(g).__name__}"
        if g.shape != r.shape:
            return False, f"{nm}: shape mismatch {tuple(g.shape)} != {tuple(r.shape)}"
        if g.dtype != r.dtype:
            return False, f"{nm}: dtype mismatch {g.dtype} != {r.dtype}"
        if g.device != r.device:
            return False, f"{nm}: device mismatch {g.device} != {r.device}"
    for i in (1, 2, 3, 4):
        if not torch.isfinite(got[i]).all().item():
            return False, f"{names[i]}: non-finite values detected"
    if ref[0].numel() == 0:
        return True, "ok"
    vr = (ref[0][..., 0] > 0) | (ref[0][..., 1] > 0)
    vg = (got[0][..., 0] > 0) | (got[0][..., 1] > 0)
    v = vr & vg
    culled = (~vr) & (~vg)
    cull_agree = (vr == vg).float().mean().item()
    r_exact = (got[0][v] == ref[0][v]).float().mean().item() if v.any() else 1.0
    r_max = (got[0][v] - ref[0][v]).abs().max().item() if v.any() else 0
    if cull_agree < 0.9995 or r_exact < 0.999 or r_max > 1:
        return False, f"cull_agree={cull_agree:.5f} radii_exact={r_exact:.4f} max={r_max}"
    if culled.any():
        if not (got[0][culled] == 0).all().item():
            return False, "radii: non-zero values on culled entries"
        for idx, nm in [(1, "m2d"), (2, "dep"), (3, "conic"), (4, "comp")]:
            if not (got[idx][culled] == 0.0).all().item():
                return False, f"{nm}: non-zero values on culled entries (max={got[idx][culled].abs().max().item():.3e})"
    if v.any():
        for idx, nm in [(1, "m2d"), (2, "dep"), (3, "conic"), (4, "comp")]:
            if not torch.allclose(got[idx][v], ref[idx][v], atol=1e-3, rtol=1e-3):
                return False, f"{nm} diff={(got[idx][v]-ref[idx][v]).abs().max().item():.3e}"
    return True, "ok"

def roofline_us(C, N):
    bytes_rw = (N * 10 + C * 25 + C * N * 9) * 4.0
    flops = C * N * 230.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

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
        from solution import gsplat_proj_2d_cov
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, C, N, W, H in [("edge_n0", 1, 0, 640, 480), ("edge_n1", 1, 1, 640, 480), ("edge_c2_n17", 2, 17, 640, 480)]:
        inp = make_inputs(C, N, W, H, dev, seed=101 + N)
        ref = ref_eager(*inp, W, H)
        got = gsplat_proj_2d_cov(*inp, W, H)
        torch.npu.synchronize()
        ok, msg = check_outputs(got, ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": msg})
            return

    cases = [
        ("c1_n65536_720p",   1,   65536, 1280,  720),
        ("c1_n262144_1080p", 1,  262144, 1920, 1080),
        ("c4_n262144_1080p", 4,  262144, 1920, 1080),
        ("c2_n524288_1080p", 2,  524288, 1920, 1080),
        ("c1_n1048576_4k",   1, 1048576, 3840, 2160),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, C, N, W, H) in enumerate(cases):
        inp = make_inputs(C, N, W, H, dev, seed=2026 + idx)
        ref = ref_eager(*inp, W, H)
        got = gsplat_proj_2d_cov(*inp, W, H)
        torch.npu.synchronize()
        ok, msg = check_outputs(got, ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": msg})
            return
        t_op = bench_us(lambda: gsplat_proj_2d_cov(*inp, W, H), warmup=6, iters=20)
        t_eg = bench_us(lambda: ref_eager(*inp, W, H), warmup=3, iters=10)
        roof = roofline_us(C, N)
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
