#!/usr/bin/env python3
"""Public dev correctness, latency, and Roofline HAP benchmark for L4 gdn_decode_16bit."""
import argparse
import math
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from solution import gdn_decode_16bit

PEAK_HBM_BPS = 1.6e12


def ref_gdn_mtp(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                num_accepted_tokens, state, output_gate, norm_weight,
                H, HV, scale, norm_eps, use_sigmoid_gate):
    D = 128
    ratio = HV // H
    num_req, width = state_indices.shape
    total_tokens = mixed_qkv.shape[0]
    out = torch.zeros(total_tokens, HV, D, device=mixed_qkv.device, dtype=torch.bfloat16)
    state_out = state.clone()

    for r in range(num_req):
        bos = int(cu_seqlens[r].item())
        eos = int(cu_seqlens[r + 1].item())
        ntok = eos - bos
        if ntok <= 0:
            continue
        acc = int(num_accepted_tokens[r].item())
        src_slot = int(state_indices[r, acc - 1].item()) if (0 < acc <= width) else 0
        if src_slot <= 0 or ntok > width:
            continue

        S = state_out[src_slot].float()
        for t in range(ntok):
            tok = bos + t
            row = mixed_qkv[tok].float()
            q = row[:H * D].view(H, D)
            k = row[H * D:2 * H * D].view(H, D)
            v = row[2 * H * D:2 * H * D + HV * D].view(HV, D)
            q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * scale
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(ratio, dim=0)
            k = k.repeat_interleave(ratio, dim=0)

            a_val = a[tok].float()
            b_val = b[tok].float()
            g = -torch.exp(a_log.float()) * F.softplus(a_val + dt_bias.float())
            decay = torch.exp(g).view(HV, 1, 1)
            beta = torch.sigmoid(b_val).view(HV, 1)

            S = S * decay
            v_pred = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
            delta = (v - v_pred) * beta
            S = S + delta.unsqueeze(-1) * k.unsqueeze(-2)
            o_raw = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1).to(torch.bfloat16).float()

            dst_slot = int(state_indices[r, t].item())
            if dst_slot > 0:
                state_out[dst_slot] = S.to(state.dtype)

            rstd = torch.rsqrt((o_raw * o_raw).mean(dim=-1, keepdim=True) + norm_eps)
            gate_in = output_gate[tok].float().view(HV, D)
            gate = torch.sigmoid(gate_in) if use_sigmoid_gate else F.silu(gate_in)
            out[tok] = (o_raw * rstd * norm_weight.float().unsqueeze(0) * gate).to(torch.bfloat16)
    return out, state_out



def ref_gdn_mtp_batched(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                        num_accepted_tokens, state_buf, output_gate, norm_weight,
                        H, HV, scale, norm_eps, use_sigmoid_gate):
    """Vectorized PyTorch eager baseline across batch B and heads HV (T-step recurrence only)."""
    D = 128
    ratio = HV // H
    B, T = state_indices.shape
    dev = mixed_qkv.device
    req_idx = torch.arange(B, device=dev, dtype=torch.long)
    src_slots = state_indices[req_idx, (num_accepted_tokens.long() - 1).clamp(0, T - 1)].long()
    S_flat = state_buf[src_slots].float().reshape(B * HV, D, D)

    row = mixed_qkv.float().view(B, T, -1)
    q_all = row[:, :, :H * D].view(B, T, H, D)
    k_all = row[:, :, H * D:2 * H * D].view(B, T, H, D)
    v_all = row[:, :, 2 * H * D:2 * H * D + HV * D].view(B, T, HV, D)
    q_all = (q_all * torch.rsqrt((q_all * q_all).sum(dim=-1, keepdim=True) + 1e-6) * scale).repeat_interleave(ratio, dim=2)
    k_all = (k_all * torch.rsqrt((k_all * k_all).sum(dim=-1, keepdim=True) + 1e-6)).repeat_interleave(ratio, dim=2)

    g_all = -torch.exp(a_log.float()).view(1, 1, HV) * F.softplus(
        a.float().view(B, T, HV) + dt_bias.float().view(1, 1, HV)
    )
    decay_all = torch.exp(g_all)
    beta_all = torch.sigmoid(b.float().view(B, T, HV))

    o_raw_steps = []
    for t in range(T):
        k_t = k_all[:, t].reshape(B * HV, D, 1)
        q_t = q_all[:, t].reshape(B * HV, D, 1)
        v_t = v_all[:, t].reshape(B * HV, D)
        dec_t = decay_all[:, t].reshape(B * HV, 1, 1)
        beta_t = beta_all[:, t].reshape(B * HV, 1)

        S_flat = S_flat * dec_t
        v_pred = torch.bmm(S_flat, k_t).squeeze(-1)
        delta = (v_t - v_pred) * beta_t
        S_flat = S_flat + delta.unsqueeze(-1) * k_t.transpose(-1, -2)
        o_t = torch.bmm(S_flat, q_t).squeeze(-1).to(torch.bfloat16).float()
        o_raw_steps.append(o_t.view(B, HV, D))

        dst_slots = state_indices[:, t].long()
        state_buf[dst_slots] = S_flat.view(B, HV, D, D).to(state_buf.dtype)

    o_raw = torch.stack(o_raw_steps, dim=1)
    rstd = torch.rsqrt((o_raw * o_raw).mean(dim=-1, keepdim=True) + norm_eps)
    gate_in = output_gate.float().view(B, T, HV, D)
    gate = torch.sigmoid(gate_in) if use_sigmoid_gate else F.silu(gate_in)
    out = (o_raw * rstd * norm_weight.float().view(1, 1, 1, D) * gate).to(torch.bfloat16).view(B * T, HV, D)
    return out, state_buf


def bench_npu(fn, warmup=8, iters=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    s = torch_npu.npu.Event(enable_timing=True)
    e = torch_npu.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def make_inputs(B, T, H, HV, state_dt, seed=42):
    torch.manual_seed(seed)
    D = 128
    total_tok = B * T
    num_slots = B * T + 2
    mixed_qkv = torch.randn(total_tok, (2 * H + HV) * D, device="npu:0", dtype=torch.bfloat16) * 0.5
    a = torch.randn(total_tok, HV, device="npu:0", dtype=torch.bfloat16) * 0.5
    b = torch.randn(total_tok, HV, device="npu:0", dtype=torch.bfloat16) * 0.5
    a_log = torch.randn(HV, device="npu:0", dtype=torch.float32) * 0.2 - 2.0
    dt_bias = torch.randn(HV, device="npu:0", dtype=torch.float32) * 0.2
    state_indices = torch.arange(1, B * T + 1, device="npu:0", dtype=torch.int32).view(B, T)
    cu_seqlens = torch.arange(0, B * T + 1, T, device="npu:0", dtype=torch.int32)
    num_accepted = torch.ones(B, device="npu:0", dtype=torch.int32)
    state = torch.randn(num_slots, HV, D, D, device="npu:0", dtype=state_dt) * 0.1
    output_gate = torch.randn(total_tok, HV * D, device="npu:0", dtype=torch.bfloat16) * 0.5
    norm_weight = torch.randn(D, device="npu:0", dtype=torch.float32) * 0.5 + 1.0
    return mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens, num_accepted, state, output_gate, norm_weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    dev_cases = [
        ("decode_b16_t1_h16_hv32_bf16", 16, 1, 16, 32, torch.bfloat16, False),
        ("mtp_b16_t4_h16_hv32_bf16",    16, 4, 16, 32, torch.bfloat16, False),
        ("mtp_b64_t2_h16_hv32_fp16",    64, 2, 16, 32, torch.float16,  False),
    ]
    if args.profile:
        name, B, T, H, HV, sdt, sg = dev_cases[1]
        inp = make_inputs(B, T, H, HV, sdt)
        out = torch.empty(B * T, HV, 128, device="npu:0", dtype=torch.bfloat16)
        for _ in range(3):
            gdn_decode_16bit(*inp, out, H, HV, 128 ** -0.5, 1e-6, sg)
        torch.npu.synchronize()
        print(f"Profiled {name}")
        return

    speedups, haps = [], []
    for name, B, T, H, HV, sdt, sg in dev_cases:
        inp = make_inputs(B, T, H, HV, sdt)
        st_ref = inp[8].clone()
        inp_ref = (*inp[:8], st_ref, *inp[9:])
        ref_out, ref_st = ref_gdn_mtp_batched(*inp_ref, H, HV, 128 ** -0.5, 1e-6, sg)
        st_run = inp[8].clone()
        inp_run = (*inp[:8], st_run, *inp[9:])
        out = torch.full((B * T, HV, 128), float("nan"), device="npu:0", dtype=torch.bfloat16)
        gdn_decode_16bit(*inp_run, out, H, HV, 128 ** -0.5, 1e-6, sg)
        torch.npu.synchronize()
        fin = torch.isfinite(out).all().item() and torch.isfinite(st_run).all().item()
        od = (out.float() - ref_out.float()).abs().max().item()
        sd = (st_run.float() - ref_st.float()).abs().max().item()
        ok = fin and torch.allclose(out.float(), ref_out.float(), atol=3e-2, rtol=3e-2) and torch.allclose(st_run.float(), ref_st.float(), atol=2e-2, rtol=2e-2)
        st_op = inp[8].clone()
        inp_op = (*inp[:8], st_op, *inp[9:])
        st_eg = inp[8].clone()
        inp_eg = (*inp[:8], st_eg, *inp[9:])
        t_op = bench_npu(lambda: gdn_decode_16bit(*inp_op, out, H, HV, 128 ** -0.5, 1e-6, sg))
        t_eager = bench_npu(lambda: ref_gdn_mtp_batched(*inp_eg, H, HV, 128 ** -0.5, 1e-6, sg), warmup=3, iters=10)
        min_bytes = B * HV * 128 * 128 * 2 * (1 + T)
        t_roof = (min_bytes / PEAK_HBM_BPS) * 1e6
        hap = min(1.0, t_roof / t_op)
        sp = t_eager / t_op
        speedups.append(sp)
        haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} out={od:.2e} st={sd:.2e} | op={t_op:8.2f}us eager={t_eager:8.1f}us | {sp:.1f}x | HAP={hap*100:5.1f}% (roof={t_roof:.1f}us)")
    gm_sp = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    gm_hap = math.exp(sum(math.log(max(h, 1e-6)) for h in haps) / len(haps))
    print(f"[DEV] Geomean speedup={gm_sp:.2f}x | Geomean HAP={gm_hap*100:.1f}%")


if __name__ == "__main__":
    main()
