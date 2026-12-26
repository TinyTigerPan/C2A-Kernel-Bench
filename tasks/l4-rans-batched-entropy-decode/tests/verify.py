import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import numpy as np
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
    banned = {"bitwise_and", "bitwise_left_shift", "bitwise_or", "bitwise_right_shift", "bucketize", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "searchsorted", "where"}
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

def ref_eager(stream_bytes, init_state, stream_pos, cdf, n_syms):
    B = stream_bytes.shape[0]
    state = init_state.clone()
    pos = stream_pos.to(torch.int64).clone()
    batch_idx = torch.arange(B, device=stream_bytes.device, dtype=torch.int64)
    out = torch.empty((B, n_syms), dtype=torch.uint8, device=stream_bytes.device)
    max_b = stream_bytes.shape[1] - 1
    for t in range(n_syms):
        slot = (state & 4095).to(torch.int32)
        sym = torch.searchsorted(cdf, slot, right=True) - 1
        c0 = cdf[sym].to(torch.int64)
        freq = (cdf[sym + 1] - cdf[sym]).to(torch.int64)
        state = freq * (state >> 12) + (slot.to(torch.int64) - c0)
        for _ in range(2):
            need = state < 65536
            if not need.any():
                break
            bval = stream_bytes[batch_idx, pos.clamp(max=max_b)].to(torch.int64)
            state = torch.where(need, (state << 8) | bval, state)
            pos = torch.where(need, pos + 1, pos)
        out[:, t] = sym.to(torch.uint8)
    return out

def make_rans_data(B, n_syms, seed, dev, sparse_zeros=24):
    rng = np.random.default_rng(seed)
    probs = 1.0 / (np.arange(1, 257) ** 1.15)
    zero_syms = rng.choice(256, size=sparse_zeros, replace=False)
    probs[zero_syms] = 0.0
    probs /= probs.sum()
    freqs = np.floor(probs * 4096).astype(np.int32)
    nonzero = np.where(probs > 0)[0]
    freqs[nonzero] = np.maximum(freqs[nonzero], 1)
    diff = 4096 - int(freqs.sum())
    if diff > 0:
        freqs[nonzero[0]] += diff
    elif diff < 0:
        order = nonzero[np.argsort(-freqs[nonzero])]
        rem = -diff
        for s in order:
            take = min(rem, int(freqs[s]) - 1)
            freqs[s] -= take
            rem -= take
            if rem == 0: break
    cdf = np.zeros(257, dtype=np.int32)
    cdf[1:] = np.cumsum(freqs)

    gt_syms = rng.choice(nonzero, size=(B, n_syms), p=freqs[nonzero] / 4096.0).astype(np.uint8)
    max_bytes = n_syms * 2 + 16
    stream_buf = np.zeros((B, max_bytes), dtype=np.uint8)
    write_ptr = np.full(B, max_bytes, dtype=np.int32)
    state = np.full(B, 1 << 16, dtype=np.uint64)
    for t in range(n_syms - 1, -1, -1):
        s = gt_syms[:, t]
        f = freqs[s].astype(np.uint64)
        c = cdf[s].astype(np.uint64)
        x_max = f << 12
        for _ in range(2):
            need = state >= x_max
            if not np.any(need): break
            idx = np.where(need)[0]
            write_ptr[idx] -= 1
            stream_buf[idx, write_ptr[idx]] = (state[idx] & 0xFF).astype(np.uint8)
            state[idx] >>= 8
        state = ((state // f) << 12) + (state % f) + c

    return (
        torch.from_numpy(stream_buf).to(dev).contiguous(),
        torch.from_numpy(state.astype(np.int64)).to(dev).contiguous(),
        torch.from_numpy(write_ptr).to(dev).contiguous(),
        torch.from_numpy(cdf).to(dev).contiguous(),
        torch.from_numpy(gt_syms).to(dev).contiguous(),
    )

def roofline_us(B, n_syms):
    bytes_rw = B * (n_syms * 1.5 + 12) + 257 * 4
    ops = B * n_syms * 12.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        from solution import rans_batched_entropy_decode
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: sparse CDF with 180 zero-freq symbols + non-aligned B=37, n_syms=99
    for ename, B, ns, sz in [
        ("edge_sparse_cdf_2byte_renorm", 16, 32, 180),
        ("edge_unaligned_b37_n99",       37, 99,  40),
    ]:
        sb, ist, sp_in, cdf, gt = make_rans_data(B, ns, 950 + B, dev, sparse_zeros=sz)
        out = rans_batched_entropy_decode(sb, ist, sp_in, cdf, ns)
        torch.npu.synchronize()
        if out.dtype != torch.uint8 or out.shape != gt.shape or not torch.equal(out, gt):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "mismatches": int((out != gt).sum().item()),
            })
            return

    cases = [
        ("rans_b1024_n64",   1024,  64),
        ("rans_b2048_n128",  2048, 128),
        ("rans_b4096_n256",  4096, 256),
        ("rans_b8192_n256",  8192, 256),
        ("rans_b16384_n512",16384, 512),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, ns) in enumerate(cases):
        sb, ist, sp_in, cdf, gt = make_rans_data(B, ns, 4000 + idx, dev)
        out = rans_batched_entropy_decode(sb, ist, sp_in, cdf, ns)
        torch.npu.synchronize()
        if out.dtype != torch.uint8 or out.shape != gt.shape or not torch.equal(out, gt):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "mismatches": int((out != gt).sum().item()),
            })
            return

        t_op = bench_us(lambda: rans_batched_entropy_decode(sb, ist, sp_in, cdf, ns), warmup=3, iters=10)
        iters_eg = 2 if ns <= 256 else 1
        t_eg = bench_us(lambda: ref_eager(sb, ist, sp_in, cdf, ns), warmup=1, iters=iters_eg)
        roof = roofline_us(B, ns)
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
