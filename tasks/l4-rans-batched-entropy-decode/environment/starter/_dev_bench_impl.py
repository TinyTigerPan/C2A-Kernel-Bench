import math, sys, time
import numpy as np
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import rans_batched_entropy_decode

HBM_PEAK_BPS = 1.6e12
VEC_OPS_PEAK = 9.2e12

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

def make_rans_data(B, n_syms, seed, dev):
    rng = np.random.default_rng(seed)
    probs = 1.0 / (np.arange(1, 257) ** 1.15)
    zero_syms = rng.choice(256, size=24, replace=False)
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
    dev = torch.device("npu:0")
    cases = [
        ("rans_b1024_n64",  1024,  64),
        ("rans_b2048_n128", 2048, 128),
        ("rans_b4096_n256", 4096, 256),
    ]
    sps, haps = [], []
    for idx, (name, B, ns) in enumerate(cases):
        sb, ist, sp_in, cdf, gt = make_rans_data(B, ns, 4000 + idx, dev)
        out = rans_batched_entropy_decode(sb, ist, sp_in, cdf, ns)
        torch.npu.synchronize()
        assert torch.equal(out, gt), f"Mismatch vs GT in {name}"
        t_op = bench_us(lambda: rans_batched_entropy_decode(sb, ist, sp_in, cdf, ns), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(sb, ist, sp_in, cdf, ns), warmup=1, iters=2)
        roof = roofline_us(B, ns)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"{name:18s} | op={t_op:8.2f} us | eager={t_eg:10.2f} us | sp={sp:7.2f}x | roof={roof:6.2f} us | HAP={hap:5.2f}%")
    print(f"Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.2f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
