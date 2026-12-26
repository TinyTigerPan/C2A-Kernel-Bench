"""Independent small-input scalar-block specification. For diagnostics only."""
import math

import torch


def one_head(q, k, v):
    def levels(x):
        mid = torch.stack([part.mean(0) for part in x.split(16)])
        top = torch.stack([part.mean(0) for part in mid.split(16)])
        return mid, top

    def best(query, keys, ids):
        return sorted(ids, key=lambda i: (-float(query @ keys[i]), i))[:8]

    q, k, v = (x.double().cpu() for x in (q, k, v))
    qm, qt = levels(q)
    km, kt = levels(k)
    vm, vt = levels(v)
    outputs = []
    for b, queries in enumerate(q.split(16)):
        parents = best(qt[b // 16], kt, range(len(kt)))
        mids = [i for p in parents for i in range(p * 16, min((p + 1) * 16, len(km)))]
        blocks = best(qm[b], km, mids)
        fine = [i for p in blocks for i in range(p * 16, min((p + 1) * 16, len(k)))]
        keys = torch.cat([k[fine], km[mids], kt])
        values = torch.cat([v[fine], vm[mids], vt])
        weights = [1] * len(fine) + [min(16, len(k) - i * 16) for i in mids]
        weights += [min(256, len(k) - i * 256) for i in range(len(kt))]
        logits = queries @ keys.T / math.sqrt(k.shape[1])
        outputs.append((logits + torch.tensor(weights).double().log()).softmax(1) @ values)
    return torch.cat(outputs).bfloat16()
