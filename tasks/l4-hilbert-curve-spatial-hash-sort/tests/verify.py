import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_OPS_PEAK = 9.2e12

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
    banned_calls = {"bitwise_xor", "bitwise_and", "bitwise_or", "bitwise_left_shift", "bitwise_right_shift", "where", "floor"}
    banned_imports = {"hilbertcurve", "hilbert"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in banned_imports:
                        return False, f"banned import {a.name} in {rel}"
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in banned_imports:
                    return False, f"banned import from {node.module} in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned_calls:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

def split3_torch(a):
    x = a.to(torch.int64) & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8))  & 0x100F00F00F00F00F
    x = (x | (x << 4))  & 0x10C30C30C30C30C3
    x = (x | (x << 2))  & 0x1249249249249249
    return x

def ref_eager(points, aabb_min, aabb_max, bits=20):
    scale = float(1 << bits)
    max_c = (1 << bits) - 1
    u = ((points - aabb_min) / (aabb_max - aabb_min)).clamp(0.0, 1.0)
    q = torch.floor(u * scale).to(torch.int64).clamp(0, max_c)
    x0 = q[:, 0].clone()
    x1 = q[:, 1].clone()
    x2 = q[:, 2].clone()
    M = 1 << (bits - 1)
    Q = M
    while Q > 1:
        P = Q - 1
        m0 = (x0 & Q).ne(0)
        x0 = torch.where(m0, x0 ^ P, x0)
        m1 = (x1 & Q).ne(0)
        t1 = (x0 ^ x1) & P
        x0 = torch.where(m1, x0 ^ P, x0 ^ t1)
        x1 = torch.where(m1, x1, x1 ^ t1)
        m2 = (x2 & Q).ne(0)
        t2 = (x0 ^ x2) & P
        x0 = torch.where(m2, x0 ^ P, x0 ^ t2)
        x2 = torch.where(m2, x2, x2 ^ t2)
        Q >>= 1
    x1 = x1 ^ x0
    x2 = x2 ^ x1
    t = torch.zeros_like(x0)
    Q = M
    while Q > 1:
        t = torch.where((x2 & Q).ne(0), t ^ (Q - 1), t)
        Q >>= 1
    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t
    return ((split3_torch(x0) << 2) | (split3_torch(x1) << 1) | split3_torch(x2)).contiguous()

def make_points(N, bits, seed, dev):
    torch.manual_seed(seed)
    aabb_min = torch.tensor([-10.0, -5.0, 0.0], dtype=torch.float32, device=dev)
    aabb_max = torch.tensor([ 10.0, 15.0, 20.0], dtype=torch.float32, device=dev)
    ints = torch.randint(0, 1 << bits, (N, 3), device=dev, dtype=torch.int64)
    u = (ints.float() + 0.5) / float(1 << bits)
    pts = aabb_min + u * (aabb_max - aabb_min)
    oob = max(1, N // 50)
    pts[:oob // 2] = aabb_min - 1.5
    pts[oob // 2:oob] = aabb_max + 1.5
    return pts.contiguous(), aabb_min, aabb_max

def roofline_us(N, bits):
    bytes_rw = N * (12 + 8) + 24
    ops = N * (bits * 12.0 + 30.0)
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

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
        from solution import hilbert_curve_spatial_hash
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: Exhaustive 8x8x8 (bits=3) bijection + unit Manhattan step property
    grid = torch.stack(torch.meshgrid(torch.arange(8), torch.arange(8), torch.arange(8), indexing="ij"), dim=-1).reshape(-1, 3).float()
    pts_g = (grid + 0.5).to(dev).contiguous()
    mn_g = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    mx_g = torch.tensor([8.0, 8.0, 8.0], dtype=torch.float32, device=dev)
    hk_ref = ref_eager(pts_g, mn_g, mx_g, bits=3)
    hk_out = hilbert_curve_spatial_hash(pts_g, mn_g, mx_g, bits=3)
    torch.npu.synchronize()
    order = torch.argsort(hk_out)
    ordered_pts = grid[order.cpu()]
    l1_steps = (ordered_pts[1:] - ordered_pts[:-1]).abs().sum(dim=-1)
    if hk_out.dtype != torch.int64 or not torch.equal(hk_out, hk_ref) or not torch.all(l1_steps == 1.0):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_8x8x8_bijection_manhattan",
        })
        return

    # Edge 2: bits=1, N=17 irregular with out-of-bounds clamping
    pts_e2, mn_e2, mx_e2 = make_points(17, 1, 999, dev)
    r2 = ref_eager(pts_e2, mn_e2, mx_e2, bits=1)
    o2 = hilbert_curve_spatial_hash(pts_e2, mn_e2, mx_e2, bits=1)
    torch.npu.synchronize()
    if o2.dtype != torch.int64 or not torch.equal(o2, r2):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_bits1_n17",
        })
        return

    cases = [
        ("hilbert_n64k_b10",    65536, 10),
        ("hilbert_n131k_b16",  131072, 16),
        ("hilbert_n262k_b20",  262144, 20),
        ("hilbert_n524k_b20",  524288, 20),
        ("hilbert_n1m_b20",   1048576, 20),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, bits) in enumerate(cases):
        pts, mn, mx = make_points(N, bits, 5000 + idx, dev)
        ref = ref_eager(pts, mn, mx, bits)
        out = hilbert_curve_spatial_hash(pts, mn, mx, bits)
        torch.npu.synchronize()
        if out.dtype != torch.int64 or out.shape != ref.shape or not torch.equal(out, ref):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "mismatches": int((out != ref).sum().item()),
            })
            return

        t_op = bench_us(lambda: hilbert_curve_spatial_hash(pts, mn, mx, bits), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(pts, mn, mx, bits), warmup=2, iters=5)
        roof = roofline_us(N, bits)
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
