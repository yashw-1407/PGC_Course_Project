"""CUDA Graph capture and synchronized whole-model measurement."""
import csv
import random
from statistics import median

import torch
from .metrics import latency, summary


class Replay:
    """One graph per configuration. Keep input, output and parameters alive."""
    def __init__(self, model, x):
        self.input = x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(10):
                model(self.input)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = model(self.input)

    def __call__(self, x):
        # Time identical GPU-resident input handling for all replay paths.
        self.input.copy_(x)
        self.graph.replay()
        return self.output


def measure(paths, x, folder, phase, rounds, count, seed, write_json):
    rng = random.Random(seed)
    times = {name: [] for name in paths}
    by_round = {name: [] for name in paths}
    with (folder / (phase + ".csv")).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["round", "position", "method", "request", "ms"])
        for r in range(1, rounds + 1):
            order = list(paths)
            rng.shuffle(order)
            for pos, name in enumerate(order, 1):
                values = latency(paths[name], x, warmup=20, count=count)
                times[name].extend(values)
                by_round[name].append(median(values))
                out.writerows((r, pos, name, i, v) for i, v in enumerate(values, 1))
            f.flush()
            print(phase, r, "of", rounds, flush=True)
    stats = {name: summary(values) for name, values in times.items()}
    write_json(folder / (phase + "_summary.json"),
               {"columns": ["median_ms", "p95_ms", "images_s"],
                "stats": stats, "round_medians_ms": by_round})
    return stats, by_round


def evidence(name, control, stats, rounds):
    delta = 100 * (stats[name][0] / stats[control][0] - 1)
    wins = sum(a < b for a, b in zip(rounds[name], rounds[control]))
    return delta, wins
