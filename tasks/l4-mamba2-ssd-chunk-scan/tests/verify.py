import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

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
    banned = {"bmm", "cumsum", "einsum", "exp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def make_inputs(B, S, H, G, P=64, N_st=64, seed=42, dev=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(B, S, H, P, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    dt = (torch.rand(B, S, H, generator=g) * 0.12 + 0.02).to(torch.float32).to(dev).contiguous()
    A = -(torch.rand(H, generator=g) * 3.0 + 0.5).to(torch.float32).to(dev).contiguous()
    B_mat = (torch.randn(B, S, G, N_st, generator=g) * 0.35).to(torch.bfloat16).to(dev).contiguous()
    C_mat = (torch.randn(B, S, G, N_st, generator=g) * 0.35).to(torch.bfloat16).to(dev).contiguous()
    D_skip = (torch.randn(H, generator=g) * 0.5).to(torch.float32).to(dev).contiguous()
    return x, dt, A, B_mat, C_mat, D_skip

def ref_eager(x, dt, A, B_mat, C_mat, D_skip, chunk_size=64):
    B, S, H, P = x.shape
    _, _, G, N_st = B_mat.shape
    hpg = H // G
    x_f = x.float()
    B_f = B_mat.float().repeat_interleave(hpg, dim=2)
    C_f = C_mat.float().repeat_interleave(hpg, dim=2)
    dA = dt * A.view(1, 1, H)
    y_out = torch.empty((B, S, H, P), dtype=torch.float32, device=x.device)
    state = torch.zeros((B, H, P, N_st), dtype=torch.float32, device=x.device)
    for start in range(0, S, chunk_size):
        end = min(start + chunk_size, S)
        L = end - start
        dA_c = dA[:, start:end, :].permute(0, 2, 1)
        dA_cs = torch.cumsum(dA_c, dim=-1)
        dt_c = dt[:, start:end, :].permute(0, 2, 1)
        x_c = x_f[:, start:end, :, :].permute(0, 2, 1, 3)
        B_c = B_f[:, start:end, :, :].permute(0, 2, 1, 3)
        C_c = C_f[:, start:end, :, :].permute(0, 2, 1, 3)
        diff = dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)
        mask = torch.tril(torch.ones((L, L), dtype=torch.bool, device=x.device))
        M = torch.exp(diff.clamp(max=0.0)) * mask
        CB = torch.matmul(C_c, B_c.transpose(-1, -2))
        y_diag = torch.matmul(CB * M, x_c * dt_c.unsqueeze(-1))
        y_off = torch.matmul(C_c, state.transpose(-1, -2)) * torch.exp(dA_cs).unsqueeze(-1)
        y_out[:, start:end, :, :] = (y_diag + y_off + x_c * D_skip.view(1, H, 1, 1)).permute(0, 2, 1, 3)
        dA_end = dA_cs[:, :, -1:]
        decay_tail = torch.exp(dA_end - dA_cs) * dt_c
        state_delta = torch.matmul((x_c * decay_tail.unsqueeze(-1)).transpose(-1, -2), B_c)
        state = state * torch.exp(dA_end).unsqueeze(-1) + state_delta
    return y_out.to(torch.bfloat16).contiguous(), state.contiguous()

def check_outputs(y_op, fs_op, y_ref, fs_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.bfloat16:
        return False, f"y shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    if fs_op.shape != fs_ref.shape or fs_op.dtype != torch.float32:
        return False, f"fs shape/dtype mismatch: {fs_op.shape} {fs_op.dtype}"
    ya, yb = y_op.float(), y_ref.float()
    y_rel = ((ya - yb).norm() / yb.norm().clamp_min(1e-8)).item()
    fs_rel = ((fs_op - fs_ref).norm() / fs_ref.norm().clamp_min(1e-8)).item()
    ok_y = torch.allclose(ya, yb, atol=2.5e-2, rtol=2.5e-2) and y_rel <= 1.0e-2
    ok_fs = torch.allclose(fs_op, fs_ref, atol=1.0e-2, rtol=1.0e-2) and fs_rel <= 5.0e-3
    if not (ok_y and ok_fs):
        return False, f"y_max={(ya-yb).abs().max().item():.3e} y_rel={y_rel:.3e} fs_max={(fs_op-fs_ref).abs().max().item():.3e} fs_rel={fs_rel:.3e}"
    return True, f"y_rel={y_rel:.2e} fs_rel={fs_rel:.2e}"

def roofline_us(B, S, H, G, P=64, N_st=64, L=64):
    bytes_rw = (2 * B * S * H * P * 2 + 2 * B * S * G * N_st * 2 + B * S * H * 4 + B * H * P * N_st * 4)
    flops = 2.0 * B * H * S * (L * N_st + L * P + 2.0 * P * N_st)
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        from solution import mamba2_ssd_chunk_scan
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, S, H, G in [
        ("edge_short_s13",  1,  13, 4, 2),
        ("edge_tail_s130",  2, 130, 8, 2),
    ]:
        inp = make_inputs(B, S, H, G, seed=700 + S, dev=dev)
        y_r, fs_r = ref_eager(*inp)
        y_o, fs_o = mamba2_ssd_chunk_scan(*inp)
        torch.npu.synchronize()
        ok, info = check_outputs(y_o, fs_o, y_r, fs_r)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("mamba2_b2_s512_h16_g2",  2,  512, 16, 2),
        ("mamba2_b2_s1024_h32_g4", 2, 1024, 32, 4),
        ("mamba2_b4_s1024_h32_g4", 4, 1024, 32, 4),
        ("mamba2_b2_s2048_h32_g8", 2, 2048, 32, 8),
        ("mamba2_b4_s2048_h32_g4", 4, 2048, 32, 4),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, S, H, G) in enumerate(cases):
        inp = make_inputs(B, S, H, G, seed=100 + idx, dev=dev)
        y_r, fs_r = ref_eager(*inp)
        y_o, fs_o = mamba2_ssd_chunk_scan(*inp)
        torch.npu.synchronize()
        ok, info = check_outputs(y_o, fs_o, y_r, fs_r)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        iters_op = 8 if S <= 1024 else 5
        iters_eg = 4 if S <= 1024 else 3
        t_op = bench_us(lambda: mamba2_ssd_chunk_scan(*inp), warmup=2, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=1, iters=iters_eg)
        roof = roofline_us(B, S, H, G)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "accuracy": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
