"""How much of a forward pass is attention, per device and patch size: times the forward as is and with attention
swapped for a no-op of the same output shape (the result is wrong; only the time matters).
python scripts/bench_attn_share.py [--device mps] [--rows 32] [--t 4096]"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from yhatmodels import ChakraTS

a = argparse.ArgumentParser()
a.add_argument("--device", default="mps")
a.add_argument("--rows", type=int, default=32)
a.add_argument("--t", type=int, default=4096)
args = a.parse_args()
torch.set_num_threads(6)
net = ChakraTS.from_pretrained("ChakraTS-OS-10M", device=args.device).net.eval()
real = F.scaled_dot_product_attention


def sync():
    if args.device == "mps":
        torch.mps.synchronize()


def fake(q, k, v, attn_mask=None, is_causal=False, **kw):
    return v[:, :, -q.shape[2] :]


torch.set_grad_enabled(False)
for p in (2, 4, 8, 16):
    n_ctx = min(args.t, 32768 * p // 16) // p
    width = (n_ctx + -(-24 // p)) * p
    v = np.full((args.rows, width), np.nan, np.float32)
    v[:, : n_ctx * p] = np.random.default_rng(0).normal(50, 10, (args.rows, n_ctx * p))
    v = torch.tensor(v, device=args.device)
    g, r = torch.arange(args.rows, device=args.device), torch.zeros(args.rows, dtype=torch.long, device=args.device)
    out = {}
    for name, fn in [("full", real), ("no attention", fake)]:
        F.scaled_dot_product_attention = fn
        net(v, g, r, patch=p, keep=3)
        sync()
        t0 = time.perf_counter()
        for _ in range(3):
            net(v, g, r, patch=p, keep=3)
        sync()
        out[name] = (time.perf_counter() - t0) / 3
    F.scaled_dot_product_attention = real
    print(f"patch {p:2} ({n_ctx} tokens): {out['full']:.3f} s per pass, attention {1 - out['no attention'] / out['full']:.0%}")
