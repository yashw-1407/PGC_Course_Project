"""Layer benchmarks for direct, coalescing, fusion and tiling experiments."""
import random
from statistics import median

import torch

from .metrics import microseconds
from .model import close, variant

STUDIES = {
    "direct": ["torch", "separate"],
    "coalescing": ["column", "separate"],
    "fusion": ["separate", "fused"],
    "tiling": ["fused", "tile16", "tile32"],
}


def study(net, engine, stage, save):
    methods = STUDIES[stage]
    rng = random.Random(42)
    trials, table = [], []
    print("Depthwise convolution + ReLU6 | median microseconds per call")
    print(
        f"{'Shape':14}"
        + "".join(f"{k:>9}" for k in methods)
    )
    for key, (x, layer) in net.samples.items():
        # Include a corner impulse to exercise padding, plus negative and saturated values.
        edge = torch.zeros_like(x)
        edge[:, :, 0, 0] = 12
        edge[:, :, -1, -1] = -10
        probes = [x, edge, torch.randn_like(x) * 20]
        reference = [layer(v) for v in probes]
        functions = {k: variant(k, layer, engine) for k in methods}
        valid, errors = {}, {}
        for k, fn in functions.items():
            observed = [fn(q) for q in probes]
            errors[k] = max(
                (v - r).abs().max().item() for v, r in zip(observed, reference)
            )
            if all(close(v, r) for v, r in zip(observed, reference)):
                valid[k] = []
            else:
                print("Rejected", key, k, "max error", errors[k])
        if not valid:
            raise RuntimeError("No valid reference")
        for i in range(5):
            order = list(valid)
            rng.shuffle(order)
            for k in order:
                us = microseconds(functions[k], x)
                valid[k].append(us)
                trials.append([key, k, i + 1, us, errors[k]])
        med = {k: median(v) for k, v in valid.items()}
        table.append([key, net.keys.count(key), *[med.get(k) for k in methods]])
        print(
            f"{key:14}"
            + "".join(f"{med[k]:9.2f}" if k in med else "   REJECT" for k in methods)
        )
    save("rounds", ["shape", "method", "round", "us", "max_abs_error"], trials)
    save("layers", ["shape", "calls", *methods], table)
    print(
        "Valid shape-method pairs:",
        len(trials) // 5,
        "/",
        len(methods) * len(net.samples),
    )
