import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12
CG_TABLE = [[0, 0, 0, 0, 1.0], [0, 1, 1, 1, 1.0], [0, 2, 2, 1, 1.0], [0, 3, 3, 1, 1.0], [0, 4, 4, 2, 1.0], [0, 5, 5, 2, 1.0], [0, 6, 6, 2, 1.0], [0, 7, 7, 2, 1.0], [0, 8, 8, 2, 1.0], [1, 0, 1, 3, 1.0], [2, 0, 2, 3, 1.0], [3, 0, 3, 3, 1.0], [1, 1, 0, 4, -0.57735026919], [2, 2, 0, 4, -0.57735026919], [3, 3, 0, 4, -0.57735026919], [1, 1, 6, 5, -0.408248290464], [1, 1, 8, 5, -0.707106781187], [1, 2, 5, 5, 0.707106781187], [1, 3, 4, 5, 0.707106781187], [2, 1, 5, 5, 0.707106781187], [2, 2, 6, 5, 0.816496580928], [2, 3, 7, 5, 0.707106781187], [3, 1, 4, 5, 0.707106781187], [3, 2, 7, 5, 0.707106781187], [3, 3, 6, 5, -0.408248290464], [3, 3, 8, 5, 0.707106781187], [1, 4, 3, 6, -0.547722557505], [1, 5, 2, 6, -0.547722557505], [1, 6, 1, 6, 0.316227766017], [1, 8, 1, 6, 0.547722557505], [2, 5, 1, 6, -0.547722557505], [2, 6, 2, 6, -0.632455532034], [2, 7, 3, 6, -0.547722557505], [3, 4, 1, 6, -0.547722557505], [3, 6, 3, 6, 0.316227766017], [3, 7, 2, 6, -0.547722557505], [3, 8, 3, 6, -0.547722557505], [4, 0, 4, 7, 1.0], [5, 0, 5, 7, 1.0], [6, 0, 6, 7, 1.0], [7, 0, 7, 7, 1.0], [8, 0, 8, 7, 1.0], [4, 1, 3, 8, -0.547722557505], [4, 3, 1, 8, -0.547722557505], [5, 1, 2, 8, -0.547722557505], [5, 2, 1, 8, -0.547722557505], [6, 1, 1, 8, 0.316227766017], [6, 2, 2, 8, -0.632455532034], [6, 3, 3, 8, 0.316227766017], [7, 2, 3, 8, -0.547722557505], [7, 3, 2, 8, -0.547722557505], [8, 1, 1, 8, 0.547722557505], [8, 3, 3, 8, -0.547722557505], [4, 4, 0, 9, 0.4472135955], [5, 5, 0, 9, 0.4472135955], [6, 6, 0, 9, 0.4472135955], [7, 7, 0, 9, 0.4472135955], [8, 8, 0, 9, 0.4472135955], [4, 4, 6, 10, 0.534522483825], [4, 5, 7, 10, -0.462910049886], [4, 6, 4, 10, 0.534522483825], [4, 7, 5, 10, -0.462910049886], [5, 4, 7, 10, -0.462910049886], [5, 5, 6, 10, -0.267261241912], [5, 5, 8, 10, 0.462910049886], [5, 6, 5, 10, -0.267261241912], [5, 7, 4, 10, -0.462910049886], [5, 8, 5, 10, 0.462910049886], [6, 4, 4, 10, 0.534522483825], [6, 5, 5, 10, -0.267261241912], [6, 6, 6, 10, -0.534522483825], [6, 7, 7, 10, -0.267261241912], [6, 8, 8, 10, 0.534522483825], [7, 4, 5, 10, -0.462910049886], [7, 5, 4, 10, -0.462910049886], [7, 6, 7, 10, -0.267261241912], [7, 7, 6, 10, -0.267261241912], [7, 7, 8, 10, -0.462910049886], [7, 8, 7, 10, -0.462910049886], [8, 5, 5, 10, 0.462910049886], [8, 6, 8, 10, 0.534522483825], [8, 7, 7, 10, -0.462910049886], [8, 8, 6, 10, 0.534522483825]]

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
    banned = {"bmm", "einsum", "index_add", "index_add_", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter_add", "scatter_add_"}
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

def build_cg_tensor(dev):
    T = torch.zeros((11, 9, 9, 9), dtype=torch.float32, device=dev)
    for i1, i2, i3, p, cg in CG_TABLE:
        T[p, i1, i2, i3] = cg
    return T

def ref_eager(x, sh, w, src_idx, row_ptr, cg_T):
    N, C, _ = x.shape
    E = sh.shape[0]
    if N == 0:
        return torch.empty((0, C, 9), dtype=torch.float32, device=x.device)
    if E == 0:
        return torch.zeros((N, C, 9), dtype=torch.float32, device=x.device)
    M = torch.einsum("ej,pijk->epik", sh, cg_T)
    x_src = x[src_idx.long()]
    edge_msg = torch.einsum("eci,ecp,epik->eck", x_src, w, M)
    deg = (row_ptr[1:] - row_ptr[:-1]).long()
    dst_idx = torch.repeat_interleave(torch.arange(N, device=x.device), deg)
    out = torch.zeros((N, C, 9), dtype=torch.float32, device=x.device)
    out.index_add_(0, dst_idx, edge_msg)
    return out

def make_cg_graph(N, E, C, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if N == 0:
        return (
            torch.zeros((0, C, 9), device=dev), torch.zeros((0, 9), device=dev),
            torch.zeros((0, C, 11), device=dev), torch.zeros((0,), dtype=torch.int32, device=dev),
            torch.zeros((1,), dtype=torch.int32, device=dev),
        )
    x = (torch.randn((N, C, 9), generator=g) * 0.3).to(dev).contiguous()
    if E == 0:
        return (
            x, torch.zeros((0, 9), device=dev), torch.zeros((0, C, 11), device=dev),
            torch.zeros((0,), dtype=torch.int32, device=dev),
            torch.zeros((N + 1,), dtype=torch.int32, device=dev),
        )
    dst = torch.randint(0, N, (E,), generator=g, dtype=torch.int32)
    dst, _ = torch.sort(dst)
    counts = torch.bincount(dst.long(), minlength=N).to(torch.int32)
    row_ptr = torch.zeros((N + 1,), dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(counts, dim=0)
    src = torch.randint(0, N, (E,), generator=g, dtype=torch.int32)
    v = torch.randn((E, 3), generator=g)
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    s3 = math.sqrt(3.0)
    sh = torch.stack([
        torch.ones_like(vx), vy, vz, vx,
        s3 * vx * vy, s3 * vy * vz, 0.5 * (3.0 * vz * vz - 1.0),
        s3 * vx * vz, 0.5 * s3 * (vx * vx - vy * vy),
    ], dim=-1)
    w = (torch.randn((E, C, 11), generator=g) * 0.2).to(dev).contiguous()
    return x, sh.to(dev).contiguous(), w, src.to(dev).contiguous(), row_ptr.to(dev).contiguous()

def roofline_us(N, E, C):
    bytes_rw = (2 * N * C * 9 + E * C * 11 + E * 9 + E + N + 1) * 4.0
    flops = E * C * 220.0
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
        from solution import equivariant_cg_tp
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    cg_T = build_cg_tensor(dev)
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, N, E, C in [
        ("edge_n0_e0", 0, 0, 64),
        ("edge_n4_e0", 4, 0, 64),
        ("edge_n7_e19_c64", 7, 19, 64),
    ]:
        inps = make_cg_graph(N, E, C, 101 + N + E, dev)
        y_op = equivariant_cg_tp(*inps)
        torch.npu.synchronize()
        if N == 0:
            if tuple(y_op.shape) != (0, C, 9):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            y_ref = ref_eager(*inps, cg_T)
            if not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "diff": (y_op - y_ref).abs().max().item(),
                })
                return

    cases = [
        ("cg_tp_n256_e8k_c64",    256,  8192,  64),
        ("cg_tp_n512_e16k_c128",  512, 16384, 128),
        ("cg_tp_n1024_e32k_c128", 1024, 32768, 128),
        ("cg_tp_n2048_e64k_c64",  2048, 65536,  64),
        ("cg_tp_n1024_e49k_c128", 1024, 49152, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, E, C) in enumerate(cases):
        inps = make_cg_graph(N, E, C, 2026 + idx, dev)
        y_ref = ref_eager(*inps, cg_T)
        y_op = equivariant_cg_tp(*inps)
        torch.npu.synchronize()
        if not torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (y_op - y_ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: equivariant_cg_tp(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps, cg_T), warmup=3, iters=10)
        roof = roofline_us(N, E, C)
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
