import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12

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
    banned = {"cumsum", "floor", "masked_select", "nonzero", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter", "scatter_", "where"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

def make_nerfacc_inputs(R, G, step_size, max_steps, seed, dev):
    torch.manual_seed(seed)
    theta = torch.rand(R, device=dev) * (2.0 * math.pi)
    phi = torch.acos((2.0 * torch.rand(R, device=dev) - 1.0).clamp(-1.0, 1.0))
    rad = 1.6 + 0.4 * torch.rand(R, device=dev)
    ox = rad * torch.sin(phi) * torch.cos(theta)
    oy = rad * torch.sin(phi) * torch.sin(theta)
    oz = rad * torch.cos(phi)
    rays_o = torch.stack([ox, oy, oz], dim=-1).contiguous()
    target = (torch.rand(R, 3, device=dev) - 0.5) * 1.4
    d = target - rays_o
    rays_d = (d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)).contiguous()
    t_min = torch.full((R,), 0.1, dtype=torch.float32, device=dev)
    t_max = torch.full((R,), 4.0, dtype=torch.float32, device=dev)
    aabb = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev)

    coords = torch.linspace(-1.0 + 1.0 / G, 1.0 - 1.0 / G, G, device=dev)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    r2 = gx * gx + gy * gy + gz * gz
    occ_bool = ((r2 >= 0.25) & (r2 <= 0.42)) | (((gx - 0.35) ** 2 + (gy + 0.25) ** 2 + gz ** 2) <= 0.06)
    occ_flat = occ_bool.reshape(-1).to(torch.int32)
    occ_bytes = occ_flat.view(-1, 8)
    shifts = torch.arange(8, device=dev, dtype=torch.int32)
    occ_bitfield = (occ_bytes << shifts).sum(dim=1).to(torch.uint8).contiguous()
    return rays_o, rays_d, t_min, t_max, occ_bitfield, aabb

def ref_nerfacc(rays_o, rays_d, t_min, t_max, occ_bitfield, aabb, step_size, max_steps):
    R = rays_o.size(0)
    dev = rays_o.device
    G = round((occ_bitfield.numel() * 8) ** (1.0 / 3.0))
    t_starts = torch.zeros((R, max_steps), dtype=torch.float32, device=dev)
    t_ends = torch.zeros((R, max_steps), dtype=torch.float32, device=dev)
    n_samples = torch.zeros((R,), dtype=torch.int32, device=dev)
    if R == 0 or max_steps <= 0:
        return t_starts, t_ends, n_samples

    inv_d = torch.where(rays_d.abs() > 1e-8, 1.0 / rays_d, torch.where(rays_d >= 0, 1e8, -1e8))
    t0_s = (aabb[:3].unsqueeze(0) - rays_o) * inv_d
    t1_s = (aabb[3:].unsqueeze(0) - rays_o) * inv_d
    t_enter = torch.maximum(t_min, torch.minimum(t0_s, t1_s).max(dim=-1).values)
    t_exit = torch.minimum(t_max, torch.maximum(t0_s, t1_s).min(dim=-1).values)
    max_span = (t_exit - t_enter).clamp(min=0.0).max().item()
    if max_span <= 0.0:
        return t_starts, t_ends, n_samples

    K_dense = int(math.ceil(max_span / step_size))
    inv_v = float(G) / (aabb[3:] - aabb[:3])
    chunk = 4096
    k_idx = torch.arange(K_dense, device=dev, dtype=torch.float32)
    for r0 in range(0, R, chunk):
        r1 = min(R, r0 + chunk)
        te = t_enter[r0:r1].unsqueeze(1)
        tx = t_exit[r0:r1].unsqueeze(1)
        s0 = te + k_idx.unsqueeze(0) * step_size
        valid = s0 < tx
        s1 = torch.minimum(s0 + step_size, tx)
        tm = 0.5 * (s0 + s1)
        pm = rays_o[r0:r1].unsqueeze(1) + tm.unsqueeze(-1) * rays_d[r0:r1].unsqueeze(1)
        ijk = torch.floor((pm - aabb[:3]) * inv_v).to(torch.int64).clamp(0, G - 1)
        vid = (ijk[..., 0] * G + ijk[..., 1]) * G + ijk[..., 2]
        occ = (((occ_bitfield[vid >> 3].to(torch.int32) >> (vid & 7).to(torch.int32)) & 1) != 0) & valid
        pos = occ.to(torch.int32).cumsum(dim=1) - 1
        keep = occ & (pos < max_steps)
        rr, kk = keep.nonzero(as_tuple=True)
        cc = pos[rr, kk].to(torch.int64)
        t_starts[r0:r1][rr, cc] = s0[rr, kk]
        t_ends[r0:r1][rr, cc] = s1[rr, kk]
        n_samples[r0:r1] = occ.sum(dim=1).clamp(max=max_steps).to(torch.int32)
    return t_starts, t_ends, n_samples

def check_nerfacc(got, ref, max_steps):
    ts_g, te_g, ns_g = got
    ts_r, te_r, ns_r = ref
    if ts_g.shape != ts_r.shape or te_g.shape != te_r.shape or ns_g.shape != ns_r.shape:
        return False, f"shape mismatch {ts_g.shape} vs {ts_r.shape}"
    if ts_g.dtype != torch.float32 or te_g.dtype != torch.float32 or ns_g.dtype != torch.int32:
        return False, f"dtype mismatch ts={ts_g.dtype} te={te_g.dtype} ns={ns_g.dtype}"
    if ts_g.device != ts_r.device or te_g.device != te_r.device or ns_g.device != ns_r.device:
        return False, f"device mismatch {ts_g.device} vs {ts_r.device}"
    if not (torch.isfinite(ts_g).all().item() and torch.isfinite(te_g).all().item()):
        return False, "non-finite values in t_starts or t_ends"
    if ns_g.numel() > 0:
        if (ns_g < 0).any().item() or (ns_g > max_steps).any().item():
            return False, f"n_samples out of [0, {max_steps}]"
    # Trailing slots must be exactly 0.0
    if max_steps > 0 and ns_g.numel() > 0:
        col = torch.arange(max_steps, device=ts_g.device).unsqueeze(0)
        trail = col >= ns_g.unsqueeze(1)
        if trail.any():
            if not ((ts_g[trail] == 0.0).all().item() and (te_g[trail] == 0.0).all().item()):
                return False, "non-zero trailing slots"
    exact_mask = (ns_g == ns_r)
    exact_frac = exact_mask.float().mean().item() if ns_g.numel() > 0 else 1.0
    max_n_diff = (ns_g - ns_r).abs().max().item() if ns_g.numel() > 0 else 0
    if exact_frac < 0.995 or max_n_diff > 1:
        return False, f"n_samples mismatch exact={exact_frac:.4f} max_diff={max_n_diff}"
    if exact_mask.any() and ts_g.size(1) > 0:
        d_s = (ts_g[exact_mask] - ts_r[exact_mask]).abs().max().item()
        d_e = (te_g[exact_mask] - te_r[exact_mask]).abs().max().item()
        if d_s > 1e-4 or d_e > 1e-4:
            return False, f"interval diff ts={d_s:.2e} te={d_e:.2e}"
    return True, f"exact={exact_frac*100:.2f}%"

def roofline_us(R, G, max_steps):
    bytes_rw = R * (8 * 4 + 2 * max_steps * 4 + 4) + (G ** 3) // 8 + 24
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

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
        from solution import nerfacc_octree_raymarch
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: rays missing AABB, empty occupancy grid, full occupancy grid truncated by max_steps, axis-aligned rays
    try:
        aabb = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev)
        rays_o = torch.tensor([[5.0, 5.0, 5.0], [-2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
        rays_d = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
        t_min = torch.tensor([0.1, 0.1, 0.1, 0.0], dtype=torch.float32, device=dev)
        t_max = torch.tensor([10.0, 5.0, 5.0, 2.0], dtype=torch.float32, device=dev)
        for fill_val in (0, 255):
            occ = torch.full((64**3 // 8,), fill_val, dtype=torch.uint8, device=dev)
            ref = ref_nerfacc(rays_o, rays_d, t_min, t_max, occ, aabb, 0.05, 16)
            got = nerfacc_octree_raymarch(rays_o, rays_d, t_min, t_max, occ, aabb, 0.05, 16)
            torch.npu.synchronize()
            ok, info = check_nerfacc(got, ref, 16)
            if not ok:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"fill={fill_val}: {info}"})
                return
        # Empty-interval edge cases: R>0 with max_steps=0, and R=0 with max_steps=16
        occ_full = torch.full((64**3 // 8,), 255, dtype=torch.uint8, device=dev)
        ref0 = ref_nerfacc(rays_o, rays_d, t_min, t_max, occ_full, aabb, 0.05, 0)
        got0 = nerfacc_octree_raymarch(rays_o, rays_d, t_min, t_max, occ_full, aabb, 0.05, 0)
        torch.npu.synchronize()
        ok0, info0 = check_nerfacc(got0, ref0, 0)
        if not ok0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"max_steps=0: {info0}"})
            return
        empty_ro = torch.empty((0, 3), dtype=torch.float32, device=dev)
        empty_rd = torch.empty((0, 3), dtype=torch.float32, device=dev)
        empty_t = torch.empty((0,), dtype=torch.float32, device=dev)
        ref_r0 = ref_nerfacc(empty_ro, empty_rd, empty_t, empty_t, occ_full, aabb, 0.05, 16)
        got_r0 = nerfacc_octree_raymarch(empty_ro, empty_rd, empty_t, empty_t, occ_full, aabb, 0.05, 16)
        torch.npu.synchronize()
        ok_r0, info_r0 = check_nerfacc(got_r0, ref_r0, 16)
        if not ok_r0:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"R=0: {info_r0}"})
            return
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "edge_error": str(e)})
        return

    cases = [
        ("rays4096_g64_s128",   4096,  64,  0.008, 128),
        ("rays16384_g64_s256",  16384, 64,  0.008, 256),
        ("rays32768_g64_s256",  32768, 64,  0.008, 256),
        ("rays16384_g128_s256", 16384, 128, 0.006, 256),
        ("rays65536_g64_s128",  65536, 64,  0.008, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, R, G, ss, ms in cases:
        inp = make_nerfacc_inputs(R, G, ss, ms, 42 + R + G, dev)
        ref = ref_nerfacc(*inp, ss, ms)
        got = nerfacc_octree_raymarch(*inp, ss, ms)
        torch.npu.synchronize()
        ok, info = check_nerfacc(got, ref, ms)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        t_op = bench_us(lambda: nerfacc_octree_raymarch(*inp, ss, ms), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_nerfacc(*inp, ss, ms), warmup=2, iters=8)
        roof = roofline_us(R, G, ms)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "quality": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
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
