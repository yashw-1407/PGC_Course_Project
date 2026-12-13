import math
import statistics as stats
import time

import torch


def latency(fn, x, warmup=50, count=200):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    samples = []
    for _ in range(count):
        start = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start))
    return samples


def summary(values):
    p95 = sorted(values)[math.ceil(0.95 * len(values)) - 1]
    return stats.median(values), p95, 1000 / stats.mean(values)


def microseconds(fn, x):
    for _ in range(10):
        fn(x)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(50):
        fn(x)
    b.record()
    b.synchronize()
    return 1000 * a.elapsed_time(b) / 50
