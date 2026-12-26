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
    banned = {"exp", "index_add", "index_add_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter_add_", "scatter_reduce", "scatter_reduce_", "where"}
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

def make_eda_inputs(N_nets, N_cells, bx, by, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    W_die, H_die = 1000.0, 1000.0
    bin_w = W_die / bx
    bin_h = H_die / by
    degs = torch.randint(2, 7, (N_nets,), generator=g, dtype=torch.int32)
    degs[::64] = torch.randint(8, 25, ((N_nets + 63) // 64,), generator=g, dtype=torch.int32)
    degs[0] = 1
    net_ptr = torch.zeros(N_nets + 1, dtype=torch.int32)
    net_ptr[1:] = torch.cumsum(degs, dim=0)
    P = int(net_ptr[-1].item())
    net_cx = torch.rand((N_nets,), generator=g) * (W_die * 0.8) + W_die * 0.1
    net_cy = torch.rand((N_nets,), generator=g) * (H_die * 0.8) + H_die * 0.1
    net_id = torch.repeat_interleave(torch.arange(N_nets), degs.to(torch.long))
    pin_x = (net_cx[net_id] + (torch.rand((P,), generator=g) - 0.5) * 60.0).clamp(0.0, W_die)
    pin_y = (net_cy[net_id] + (torch.rand((P,), generator=g) - 0.5) * 60.0).clamp(0.0, H_die)
    net_weight = 0.5 + 1.5 * torch.rand((N_nets,), generator=g)
    gamma = 10.0
    cell_w = bin_w * (0.3 + 1.4 * torch.rand((N_cells,), generator=g))
    cell_h = bin_h * (0.3 + 1.4 * torch.rand((N_cells,), generator=g))
    cell_x = torch.rand((N_cells,), generator=g) * (W_die - cell_w)
    cell_y = torch.rand((N_cells,), generator=g) * (H_die - cell_h)
    return (
        pin_x.to(dev).contiguous(), pin_y.to(dev).contiguous(),
        net_ptr.to(dev).contiguous(), net_weight.to(dev).contiguous(), gamma,
        cell_x.to(dev).contiguous(), cell_y.to(dev).contiguous(),
        cell_w.to(dev).contiguous(), cell_h.to(dev).contiguous(),
        bin_w, bin_h, bx, by,
    )

def ref_eager(pin_x, pin_y, net_ptr, net_weight, gamma, cell_x, cell_y, cell_w, cell_h, bin_w, bin_h, num_bins_x, num_bins_y):
    dev = pin_x.device
    N_nets = net_weight.numel()
    deg = net_ptr[1:] - net_ptr[:-1]
    net_id = torch.repeat_interleave(torch.arange(N_nets, device=dev, dtype=torch.long), deg.to(torch.long))
    inv_g = 1.0 / gamma
    grads = []
    for coord in (pin_x, pin_y):
        c_max = torch.full((N_nets,), -1e30, device=dev, dtype=torch.float32)
        c_max.scatter_reduce_(0, net_id, coord, reduce="amax", include_self=True)
        c_min = torch.full((N_nets,), 1e30, device=dev, dtype=torch.float32)
        c_min.scatter_reduce_(0, net_id, coord, reduce="amin", include_self=True)
        ep = torch.exp((coord - c_max[net_id]) * inv_g)
        em = torch.exp((c_min[net_id] - coord) * inv_g)
        Sp = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, ep)
        Xp = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, coord * ep)
        Sm = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, em)
        Xm = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, coord * em)
        inv_Sp = (1.0 / Sp.clamp(min=1e-30))[net_id]
        inv_Sm = (1.0 / Sm.clamp(min=1e-30))[net_id]
        ap = (Xp / Sp.clamp(min=1e-30))[net_id]
        bm = (Xm / Sm.clamp(min=1e-30))[net_id]
        g = net_weight[net_id] * (
            (ep * inv_Sp) * (1.0 + (coord - ap) * inv_g)
            - (em * inv_Sm) * (1.0 - (coord - bm) * inv_g)
        )
        g = torch.where(deg[net_id] > 1, g, torch.zeros_like(g))
        grads.append(g)

    x0 = cell_x; x1 = cell_x + cell_w
    y0 = cell_y; y1 = cell_y + cell_h
    bx0 = torch.floor(x0 / bin_w).to(torch.long).clamp(0, num_bins_x - 1)
    by0 = torch.floor(y0 / bin_h).to(torch.long).clamp(0, num_bins_y - 1)
    max_sx = int(math.ceil(cell_w.max().item() / bin_w)) + 2 if cell_w.numel() > 0 else 0
    max_sy = int(math.ceil(cell_h.max().item() / bin_h)) + 2 if cell_h.numel() > 0 else 0
    dmap = torch.zeros(num_bins_y * num_bins_x, device=dev, dtype=torch.float32)
    for dy in range(max_sy):
        by = by0 + dy
        vy = by < num_bins_y
        by_c = by.clamp(max=num_bins_y - 1)
        oy = (torch.minimum(y1, (by_c + 1).to(torch.float32) * float(bin_h)) - torch.maximum(y0, by_c.to(torch.float32) * float(bin_h))).clamp(min=0.0) * vy.to(torch.float32)
        for dx in range(max_sx):
            bx = bx0 + dx
            vx = bx < num_bins_x
            bx_c = bx.clamp(max=num_bins_x - 1)
            ox = (torch.minimum(x1, (bx_c + 1).to(torch.float32) * float(bin_w)) - torch.maximum(x0, bx_c.to(torch.float32) * float(bin_w))).clamp(min=0.0) * vx.to(torch.float32)
            dmap.index_add_(0, by_c * num_bins_x + bx_c, ox * oy)
    return grads[0], grads[1], dmap.view(num_bins_y, num_bins_x)

def roofline_us(P, N_nets, N_cells, bx, by):
    bytes_rw = (4 * P + 2 * N_nets + 4 * N_cells + bx * by) * 4.0
    flops = P * 60.0 + N_cells * 32.0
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
        from solution import dreamplace_electric_field
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, Nn, Nc, bx, by in [
        ("edge_small_16_32_8x8", 16, 32, 8, 8),
        ("edge_med_97_113_16x24", 97, 113, 16, 24),
    ]:
        inp = make_eda_inputs(Nn, Nc, bx, by, 101 + Nn, dev)
        rgx, rgy, rdm = ref_eager(*inp)
        ogx, ogy, odm = dreamplace_electric_field(*inp)
        torch.npu.synchronize()
        meta_ok = (
            isinstance(ogx, torch.Tensor) and isinstance(ogy, torch.Tensor) and isinstance(odm, torch.Tensor)
            and tuple(ogx.shape) == tuple(rgx.shape) and tuple(ogy.shape) == tuple(rgy.shape) and tuple(odm.shape) == tuple(rdm.shape)
            and ogx.dtype == torch.float32 and ogy.dtype == torch.float32 and odm.dtype == torch.float32
            and ogx.device == dev and ogy.device == dev and odm.device == dev
            and torch.isfinite(ogx).all().item() and torch.isfinite(ogy).all().item() and torch.isfinite(odm).all().item()
        )
        if not (meta_ok
                and torch.allclose(ogx, rgx, atol=1e-4, rtol=1e-4)
                and torch.allclose(ogy, rgy, atol=1e-4, rtol=1e-4)
                and torch.allclose(odm, rdm, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, "meta_ok": meta_ok,
                "dgx": (ogx - rgx).abs().max().item() if meta_ok else -1.0,
                "dgy": (ogy - rgy).abs().max().item() if meta_ok else -1.0,
                "ddm": (odm - rdm).abs().max().item() if meta_ok else -1.0,
            })
            return

    cases = [
        ("eda_n8k_c16k_b64",   8192,  16384,  64,  64),
        ("eda_n16k_c32k_b64", 16384,  32768,  64,  64),
        ("eda_n32k_c65k_b128",32768,  65536, 128, 128),
        ("eda_n49k_c98k_b128",49152,  98304, 128, 128),
        ("eda_n65k_c131k_b128",65536,131072, 128, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, Nn, Nc, bx, by) in enumerate(cases):
        inp = make_eda_inputs(Nn, Nc, bx, by, 4046 + idx, dev)
        rgx, rgy, rdm = ref_eager(*inp)
        ogx, ogy, odm = dreamplace_electric_field(*inp)
        torch.npu.synchronize()
        meta_ok = (
            isinstance(ogx, torch.Tensor) and isinstance(ogy, torch.Tensor) and isinstance(odm, torch.Tensor)
            and tuple(ogx.shape) == tuple(rgx.shape) and tuple(ogy.shape) == tuple(rgy.shape) and tuple(odm.shape) == tuple(rdm.shape)
            and ogx.dtype == torch.float32 and ogy.dtype == torch.float32 and odm.dtype == torch.float32
            and ogx.device == dev and ogy.device == dev and odm.device == dev
            and torch.isfinite(ogx).all().item() and torch.isfinite(ogy).all().item() and torch.isfinite(odm).all().item()
        )
        if not (meta_ok
                and torch.allclose(ogx, rgx, atol=1e-4, rtol=1e-4)
                and torch.allclose(ogy, rgy, atol=1e-4, rtol=1e-4)
                and torch.allclose(odm, rdm, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, "meta_ok": meta_ok,
                "dgx": (ogx - rgx).abs().max().item() if meta_ok else -1.0,
                "dgy": (ogy - rgy).abs().max().item() if meta_ok else -1.0,
                "ddm": (odm - rdm).abs().max().item() if meta_ok else -1.0,
            })
            return
        t_op = bench_us(lambda: dreamplace_electric_field(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(inp[0].numel(), Nn, Nc, bx, by)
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
