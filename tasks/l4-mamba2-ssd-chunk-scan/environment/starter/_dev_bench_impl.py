import math, time
import torch, torch_npu
from solution import mamba2_ssd_chunk_scan

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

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

def roofline_us(B, S, H, G, P=64, N_st=64, L=64):
    bytes_rw = (2 * B * S * H * P * 2 + 2 * B * S * G * N_st * 2 + B * S * H * 4 + B * H * P * N_st * 4)
    flops = 2.0 * B * H * S * (L * N_st + L * P + 2.0 * P * N_st)
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

if __name__ == "__main__":
    dev = torch.device("npu:0")
    cases = [
        ("mamba2_b2_s512_h16_g2",  2,  512, 16, 2),
        ("mamba2_b2_s1024_h32_g4", 2, 1024, 32, 4),
        ("mamba2_b4_s1024_h32_g4", 4, 1024, 32, 4),
    ]
    for idx, (name, B, S, H, G) in enumerate(cases):
        inp = make_inputs(B, S, H, G, seed=100 + idx, dev=dev)
        y_r, fs_r = ref_eager(*inp)
        y_o, fs_o = mamba2_ssd_chunk_scan(*inp)
        torch.npu.synchronize()
        y_max = (y_o.float() - y_r.float()).abs().max().item()
        fs_max = (fs_o - fs_r).abs().max().item()
        t_op = bench_us(lambda: mamba2_ssd_chunk_scan(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=1, iters=4)
        roof = roofline_us(B, S, H, G)
        print(f"[DEV] {name:24s} | y_max={y_max:.2e} fs_max={fs_max:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {t_eg/t_op:6.2f}x | HAP={min(100.0, roof/t_op*100.0):5.2f}%")
