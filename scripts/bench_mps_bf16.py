"""Would bf16 autocast on the Apple GPU (as on NVIDIA, the precision the model was trained in) be faster, and how far
does it move the forecasts from fp32? Times "pro" both ways and reports the relative median difference.
python scripts/bench_mps_bf16.py"""

from __future__ import annotations

import time

import numpy as np
import torch

import yhatmodels.ts.predictor as P
from yhatmodels import ChakraTS

model = ChakraTS.from_pretrained("ChakraTS-OS-10M", device="mps")
rng = np.random.default_rng(0)


def data(n, t):
    x = np.arange(t)
    return np.stack([(50 + 20 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 5, t)) * (1 + 0.1 * i) for i in range(n)]).astype(np.float32)


orig = P.Predictor._one_pass


def bf16_pass(self, series, h):
    with torch.autocast("mps", dtype=torch.bfloat16):
        return orig(self, series, h)


for n, t in [(1, 4096), (16, 4096), (16, 8760)]:
    y = data(n, t)
    res = {}
    for name, fn in [("fp32", orig), ("bf16", bf16_pass)]:
        P.Predictor._one_pass = fn
        model.forecast(y[:1], h=24)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        res[name] = np.asarray(model.forecast(y, h=24, quantiles=[0.1, 0.5, 0.9]), np.float32)
        torch.mps.synchronize()
        res[name + "_s"] = time.perf_counter() - t0
    P.Predictor._one_pass = orig
    med = res["fp32"][..., 1]
    rel = np.abs(res["bf16"][..., 1] - med).mean() / np.abs(med).mean()
    print(f"{n}x{t}: fp32 {res['fp32_s']:.2f} s, bf16 {res['bf16_s']:.2f} s | median moves {rel:.2%} on average")
