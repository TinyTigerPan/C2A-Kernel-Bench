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
    banned = {"clamp", "cross", "exp", "index_select", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter", "where"}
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

def make_scene(H, W, N, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    grid_h = (H + 15) // 16
    grid_w = (W + 15) // 16
    num_tiles = grid_h * grid_w
    means2d = torch.empty(N, 2, dtype=torch.float32)
    means2d[:, 0] = torch.rand(N, generator=g) * W
    means2d[:, 1] = torch.rand(N, generator=g) * H
    sx = torch.rand(N, generator=g) * 6.0 + 2.5
    sy = torch.rand(N, generator=g) * 6.0 + 2.5
    theta = torch.rand(N, generator=g) * math.pi
    ct, st = torch.cos(theta), torch.sin(theta)
    tilt_u = (torch.rand(N, generator=g) - 0.5) * 0.04
    tilt_v = (torch.rand(N, generator=g) - 0.5) * 0.04
    M = torch.zeros(N, 3, 3, dtype=torch.float32)
    M[:, 0, 0] = sx * ct + means2d[:, 0] * tilt_u
    M[:, 0, 1] = -sy * st + means2d[:, 0] * tilt_v
    M[:, 0, 2] = means2d[:, 0]
    M[:, 1, 0] = sx * st + means2d[:, 1] * tilt_u
    M[:, 1, 1] = sy * ct + means2d[:, 1] * tilt_v
    M[:, 1, 2] = means2d[:, 1]
    M[:, 2, 0] = tilt_u
    M[:, 2, 1] = tilt_v
    M[:, 2, 2] = 1.0
    colors = torch.rand(N, 3, generator=g, dtype=torch.float32)
    nrm_raw = torch.randn(N, 3, generator=g, dtype=torch.float32)
    normals = nrm_raw / nrm_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    opacities = torch.rand(N, generator=g, dtype=torch.float32) * 0.65 + 0.15
    bg = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    rad = torch.ceil(3.0 * torch.maximum(sx, sy)).to(torch.int32)
    tx0 = torch.clamp((means2d[:, 0].to(torch.int32) - rad) // 16, 0, grid_w - 1)
    tx1 = torch.clamp((means2d[:, 0].to(torch.int32) + rad) // 16, 0, grid_w - 1)
    ty0 = torch.clamp((means2d[:, 1].to(torch.int32) - rad) // 16, 0, grid_h - 1)
    ty1 = torch.clamp((means2d[:, 1].to(torch.int32) + rad) // 16, 0, grid_h - 1)
    buckets = [[] for _ in range(num_tiles)]
    tx0_l, tx1_l, ty0_l, ty1_l = tx0.tolist(), tx1.tolist(), ty0.tolist(), ty1.tolist()
    for gid in range(N):
        for ty in range(ty0_l[gid], ty1_l[gid] + 1):
            row_off = ty * grid_w
            for tx in range(tx0_l[gid], tx1_l[gid] + 1):
                buckets[row_off + tx].append(gid)
    offsets, flat = [0], []
    for b in buckets:
        flat.extend(b)
        offsets.append(len(flat))
    return (means2d.to(dev), M.to(dev), colors.to(dev), normals.to(dev), opacities.to(dev),
            torch.tensor(offsets, dtype=torch.int32, device=dev),
            torch.tensor(flat, dtype=torch.int32, device=dev), bg.to(dev))

def ref_eager(means2d, ray_transforms, colors, normals, opacities, tile_offsets, gauss_ids, bg, H, W, count_evals=False):
    device = means2d.device
    grid_h, grid_w = (H + 15) // 16, (W + 15) // 16
    num_tiles = grid_h * grid_w
    counts = tile_offsets[1:] - tile_offsets[:-1]
    max_len = int(counts.max().item()) if num_tiles > 0 else 0
    ty = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
    tx = torch.arange(grid_w, device=device).repeat(grid_h)
    ly = torch.arange(16, device=device).repeat_interleave(16)
    lx = torch.arange(16, device=device).repeat(16)
    py_i = ty[:, None] * 16 + ly[None, :]
    px_i = tx[:, None] * 16 + lx[None, :]
    inside = (py_i < H) & (px_i < W)
    px, py = px_i.float() + 0.5, py_i.float() + 0.5
    T = torch.ones((num_tiles, 256), dtype=torch.float32, device=device)
    rgb = torch.zeros((num_tiles, 256, 3), dtype=torch.float32, device=device)
    nrm = torch.zeros((num_tiles, 256, 3), dtype=torch.float32, device=device)
    done = ~inside
    total_evals = 0
    if max_len > 0 and gauss_ids.numel() > 0:
        steps = torch.arange(max_len, device=device)[None, :]
        valid_step = steps < counts[:, None]
        idx_mat = (tile_offsets[:-1, None] + steps).clamp(max=gauss_ids.numel() - 1)
        gid_mat = gauss_ids[idx_mat]
        for t in range(max_len):
            g = gid_mat[:, t]
            vs = valid_step[:, t:t+1]
            if count_evals:
                total_evals += int((vs & (~done)).sum().item())
            M = ray_transforms[g]
            hu = px.unsqueeze(-1) * M[:, 2:3, :] - M[:, 0:1, :]
            hv = py.unsqueeze(-1) * M[:, 2:3, :] - M[:, 1:2, :]
            rc = torch.cross(hu, hv, dim=-1)
            cz = rc[..., 2]
            ok_z = cz.abs() > 1e-6
            safe_cz = torch.where(ok_z, cz, torch.ones_like(cz))
            gw3 = (rc[..., 0] / safe_cz).square() + (rc[..., 1] / safe_cz).square()
            m = means2d[g]
            gw2 = 2.0 * ((m[:, 0:1] - px).square() + (m[:, 1:2] - py).square())
            sigma = 0.5 * torch.minimum(gw3, gw2)
            alpha = (opacities[g].unsqueeze(1) * torch.exp(-sigma.clamp(min=0.0))).clamp(max=0.999)
            contrib = vs & (~done) & ok_z & (alpha >= (1.0 / 255.0))
            next_T = T * (1.0 - alpha)
            sat = contrib & (next_T <= 1e-4)
            done = done | sat
            blend = contrib & (~sat)
            vis = torch.where(blend, alpha * T, torch.zeros_like(T))
            rgb = rgb + vis.unsqueeze(-1) * colors[g].unsqueeze(1)
            nrm = nrm + vis.unsqueeze(-1) * normals[g].unsqueeze(1)
            T = torch.where(blend, next_T, T)
            if done.all(): break
    rgb = rgb + T.unsqueeze(-1) * bg.view(1, 1, 3)
    alp = 1.0 - T
    rgb_img = rgb.view(grid_h, grid_w, 16, 16, 3).permute(0, 2, 1, 3, 4).reshape(grid_h*16, grid_w*16, 3)[:H, :W].contiguous()
    nrm_img = nrm.view(grid_h, grid_w, 16, 16, 3).permute(0, 2, 1, 3, 4).reshape(grid_h*16, grid_w*16, 3)[:H, :W].contiguous()
    alp_img = alp.view(grid_h, grid_w, 16, 16).permute(0, 2, 1, 3).reshape(grid_h*16, grid_w*16)[:H, :W].contiguous()
    if count_evals:
        return rgb_img, nrm_img, alp_img, total_evals
    return rgb_img, nrm_img, alp_img

def roofline_us(N, n_isects, num_tiles, H, W, total_evals):
    bytes_rw = (N * 18 + n_isects + (num_tiles + 1) + H * W * 7) * 4.0
    flops = 44.0 * total_evals
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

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
        from solution import gsplat_2dgs_surfel_rasterize
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: partial tile 25x37
    inp_p = make_scene(25, 37, 64, dev, seed=77)
    rc_r, rn_r, ra_r = ref_eager(*inp_p, 25, 37)
    rc_o, rn_o, ra_o = gsplat_2dgs_surfel_rasterize(*inp_p, 25, 37)
    torch.npu.synchronize()
    if (rc_o - rc_r).abs().max().item() >= 5e-3 or (rn_o - rn_r).abs().max().item() >= 5e-3 or (ra_o - ra_r).abs().max().item() >= 5e-3:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "partial_tile_25x37"})
        return

    # Edge 2: empty tiles
    inp_e = make_scene(32, 32, 0, dev, seed=88)
    rc_r, rn_r, ra_r = ref_eager(*inp_e, 32, 32)
    rc_o, rn_o, ra_o = gsplat_2dgs_surfel_rasterize(*inp_e, 32, 32)
    torch.npu.synchronize()
    if (rc_o - rc_r).abs().max().item() >= 1e-5 or (rn_o - rn_r).abs().max().item() >= 1e-5 or (ra_o - ra_r).abs().max().item() >= 1e-5:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "empty_tiles"})
        return

    # Edge 3: degenerate parallel surfel (p.z == 0)
    inp_d = make_scene(16, 16, 4, dev, seed=99)
    inp_d[1][0].zero_()
    rc_r, rn_r, ra_r = ref_eager(*inp_d, 16, 16)
    rc_o, rn_o, ra_o = gsplat_2dgs_surfel_rasterize(*inp_d, 16, 16)
    torch.npu.synchronize()
    if torch.isnan(rc_o).any() or (rc_o - rc_r).abs().max().item() >= 5e-3 or (rn_o - rn_r).abs().max().item() >= 5e-3:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "degenerate_pz_zero"})
        return

    cases = [
        ("scene_256x256_n4096",        256,  256,  4096),
        ("scene_512x512_n16384",       512,  512, 16384),
        ("scene_720x1280_n32768",      720, 1280, 32768),
        ("scene_512x512_dense_n32768", 512,  512, 32768),
        ("scene_1024x1024_n65536",    1024, 1024, 65536),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, H, W, N in cases:
        inp = make_scene(H, W, N, dev, seed=42)
        rc_r, rn_r, ra_r, evals = ref_eager(*inp, H, W, count_evals=True)
        rc_o, rn_o, ra_o = gsplat_2dgs_surfel_rasterize(*inp, H, W)
        torch.npu.synchronize()
        mc = (rc_o - rc_r).abs().mean().item()
        xc = (rc_o - rc_r).abs().max().item()
        mn = (rn_o - rn_r).abs().mean().item()
        xn = (rn_o - rn_r).abs().max().item()
        xa = (ra_o - ra_r).abs().max().item()
        if not (mc < 2e-4 and mn < 2e-4 and xc < 1e-2 and xn < 1e-2 and xa < 5e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "mean_c": mc, "max_c": xc, "mean_n": mn, "max_n": xn, "max_a": xa,
            })
            return
        t_op = bench_us(lambda: gsplat_2dgs_surfel_rasterize(*inp, H, W), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(*inp, H, W), warmup=1, iters=3)
        num_tiles = ((H + 15) // 16) * ((W + 15) // 16)
        roof = roofline_us(N, inp[6].numel(), num_tiles, H, W, evals)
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
