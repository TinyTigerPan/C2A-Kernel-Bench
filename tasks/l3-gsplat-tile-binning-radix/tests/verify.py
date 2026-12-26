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
    banned = {"argsort", "bincount", "bucketize", "cumsum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter", "searchsorted", "sort", "topk"}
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

def make_inputs(tile_w, tile_h, N, tile_size=16, max_rad=24, seed=42, dev=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    W, H = tile_w * tile_size, tile_h * tile_size
    means2d = torch.empty((N, 2), dtype=torch.float32)
    means2d[:, 0] = torch.rand(N, generator=g) * (W + 16) - 8.0
    means2d[:, 1] = torch.rand(N, generator=g) * (H + 16) - 8.0
    radii = torch.randint(-2, max_rad + 1, (N,), generator=g, dtype=torch.int32)
    depths = (torch.rand(N, generator=g) * 50.0 + 0.5).to(torch.float32)
    return means2d.to(dev).contiguous(), radii.to(dev).contiguous(), depths.to(dev).contiguous()

def ref_eager(means2d, radii, depths, tile_w, tile_h, tile_size=16):
    dev = means2d.device
    N = means2d.shape[0]
    num_tiles = tile_w * tile_h
    valid = radii > 0
    inv_ts = 1.0 / float(tile_size)
    tr = radii.float() * inv_ts
    tx = means2d[:, 0] * inv_ts
    ty = means2d[:, 1] * inv_ts
    tx_min = torch.floor(tx - tr).to(torch.int32).clamp(0, tile_w)
    ty_min = torch.floor(ty - tr).to(torch.int32).clamp(0, tile_h)
    tx_max = torch.ceil(tx + tr).to(torch.int32).clamp(0, tile_w)
    ty_max = torch.ceil(ty + tr).to(torch.int32).clamp(0, tile_h)
    dx = (tx_max - tx_min).clamp(min=0)
    dy = (ty_max - ty_min).clamp(min=0)
    tiles_per_gauss = torch.where(valid, dx * dy, torch.zeros_like(dx)).to(torch.int32)
    total = int(tiles_per_gauss.sum().item())
    if total == 0:
        return tiles_per_gauss, torch.zeros(num_tiles + 1, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.int32, device=dev)
    g_ids = torch.repeat_interleave(torch.arange(N, dtype=torch.int32, device=dev), tiles_per_gauss)
    cum = torch.cumsum(tiles_per_gauss, dim=0)
    starts = cum - tiles_per_gauss
    local_idx = torch.arange(total, dtype=torch.int32, device=dev) - torch.repeat_interleave(starts, tiles_per_gauss)
    dx_rep = dx[g_ids.long()]
    ly = torch.div(local_idx, dx_rep, rounding_mode="floor")
    lx = local_idx - ly * dx_rep
    tile_ids = (ty_min[g_ids.long()] + ly) * tile_w + (tx_min[g_ids.long()] + lx)
    d_bits = depths[g_ids.long()].view(torch.int32).to(torch.int64)
    keys = tile_ids.to(torch.int64) * 4294967296 + d_bits
    order = torch.argsort(keys, stable=True)
    sorted_g = g_ids[order].to(torch.int32).contiguous()
    counts = torch.bincount(tile_ids[order].long(), minlength=num_tiles).to(torch.int32)
    offsets = torch.zeros(num_tiles + 1, dtype=torch.int32, device=dev)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return tiles_per_gauss, offsets, sorted_g

def roofline_us(N, num_tiles, M):
    bytes_rw = (N * 20 + (num_tiles + 1) * 4 + M * 28)
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=2, iters=8):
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
        from solution import gsplat_tile_binning
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: all culled (radii <= 0)
    m_c = torch.zeros((128, 2), dtype=torch.float32, device=dev)
    r_c = torch.full((128,), -1, dtype=torch.int32, device=dev)
    d_c = torch.ones((128,), dtype=torch.float32, device=dev)
    rt, ro, rg = ref_eager(m_c, r_c, d_c, 8, 8, 16)
    ot, oo, og = gsplat_tile_binning(m_c, r_c, d_c, 8, 8, 16)
    torch.npu.synchronize()
    if not (torch.equal(rt, ot) and torch.equal(ro, oo) and torch.equal(rg, og)):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "all_culled"})
        return

    # Edge 2: tied depths + out-of-bounds Gaussians
    m_t, r_t, d_t = make_inputs(8, 8, 512, max_rad=20, seed=777, dev=dev)
    d_t = torch.round(d_t * 2.0) / 2.0  # force many exact depth ties!
    rt, ro, rg = ref_eager(m_t, r_t, d_t, 8, 8, 16)
    ot, oo, og = gsplat_tile_binning(m_t, r_t, d_t, 8, 8, 16)
    torch.npu.synchronize()
    if not (torch.equal(rt, ot) and torch.equal(ro, oo) and torch.equal(rg, og)):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "tied_depths_oob"})
        return

    cases = [
        ("bin_256x256_n8192",        16, 16,   8192, 24),
        ("bin_512x512_n32768",       32, 32,  32768, 24),
        ("bin_720x1280_n65536",      80, 45,  65536, 24),
        ("bin_512x512_dense_n65536", 32, 32,  65536, 40),
        ("bin_1024x1024_n131072",    64, 64, 131072, 28),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, tw, th, N, mrad) in enumerate(cases):
        inp = make_inputs(tw, th, N, max_rad=mrad, seed=400 + idx, dev=dev)
        rt, ro, rg = ref_eager(*inp, tw, th, 16)
        ot, oo, og = gsplat_tile_binning(*inp, tw, th, 16)
        torch.npu.synchronize()
        if not (torch.equal(rt, ot) and torch.equal(ro, oo) and torch.equal(rg, og)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "tpg_eq": bool(torch.equal(rt, ot)), "off_eq": bool(torch.equal(ro, oo)), "gid_eq": bool(torch.equal(rg, og)),
            })
            return
        t_op = bench_us(lambda: gsplat_tile_binning(*inp, tw, th, 16), warmup=2, iters=6)
        t_eg = bench_us(lambda: ref_eager(*inp, tw, th, 16), warmup=1, iters=4)
        roof = roofline_us(N, tw * th, rg.numel())
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "M_total": int(rg.numel()), "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
