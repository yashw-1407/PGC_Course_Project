"""Batch-one MobileNetV2. Run manually from the folder containing run.py."""
import csv
import random
import time
from datetime import datetime
from statistics import median

import torch
from run import RESULTS, fingerprint, require_plan, write_json
from src.driver import Engine
from src.metrics import latency, summary
from src.model import Network, close, files, image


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


def measure(paths, x, folder, phase, rounds, count, seed):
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


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    info = fingerprint()
    plan = require_plan(info, "compare")
    folder = RESULTS / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_refine")
    folder.mkdir(parents=True)
    print("MobileNetV2 |", info["gpu"], "| FP32 | batch 1")
    print("Results:", folder.name)
    write_json(folder / "environment.json", info)
    rows = files()
    assert len(rows) == len({r["sha256"] for r in rows}) == 100
    inputs = [image(row).cuda() for row in rows]
    x = inputs[0]
    net = Network(x)
    refs = [net.original(q) for q in inputs]
    torch.cuda.synchronize()
    start = time.perf_counter()
    engine = Engine(torch)
    choices = plan["choices"]
    plans = {
        "folded": dict.fromkeys(choices, "torch"),
        "selected": choices,
        "fused": dict.fromkeys(choices, "fused"),
        "large_only": {k: "fused" if int(k.split("x")[0]) >= 56 else "torch" for k in choices},
        "small_only": {k: "fused" if int(k.split("x")[0]) <= 28 else "torch" for k in choices},
        "mixed": {k: "tile32" if k.endswith("_s2") else "fused" for k in choices},
    }
    write_json(folder / "plans.json", plans)
    # bind mutates one network. Capture each immediately. net.blocks holds
    # all folded weights, including those referenced by custom CUDA kernels.
    paths = {}
    with (folder / "validation.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["method", "image", "within_tolerance", "original", "prediction", "max_error"])
        for name, mapping in plans.items():
            model = net.bind("selected", engine, {"choices": mapping})
            replay = Replay(model, x)
            passed = 0
            for row, q, ref in zip(rows, inputs, refs):
                y = replay(q)
                a, b = ref.argmax().item(), y.argmax().item()
                ok = close(ref, y)
                passed += int(ok and a == b)
                out.writerow([name, row["filename"], ok, a, b, (ref-y).abs().max().item()])
            print("Graph", name, "| tolerance and prediction match", passed, "/ 100", flush=True)
            if passed == 100:
                paths[name] = replay
    if "folded" not in paths or len(paths) < 2:
        raise SystemExit("Insufficient valid paths. Check validation.csv.")
    search, _ = measure(paths, x, folder, "search", 5, 60, 42)
    candidate = min((k for k in paths if k != "folded"), key=lambda k: search[k][0])
    print("Custom finalist:", candidate)
    write_json(folder / "finalist.json", {"candidate": candidate, "setup_and_search_s": time.perf_counter()-start})
    # Freeze the finalist before collecting fresh measurements.
    final = {"original": net.original, "folded_eager": net.bind("folded", engine, plan),
             "folded_graph": paths["folded"], "custom_graph": paths[candidate]}
    stats, rounds = measure(final, x, folder, "test", 7, 100, 117)
    print("GPU input | synchronized | 700 requests per method")
    print("Method          Median ms    p95 ms   Images/s")
    for k, (m, p, h) in stats.items():
        print(f"{k:16}{m:9.5f} {p:9.4f} {h:10.2f}")
    def wins_test(name, control):
        delta, wins = evidence(name, control, stats, rounds)
        print(f"{name} vs {control}: {delta:+.2f}% latency | {wins}/7 round wins")
        return delta <= -2 and wins >= 5

    # Practical acceptance rule, not a statistical significance test.
    graph_ok = wins_test("folded_graph", "folded_eager")
    custom_ok = wins_test("custom_graph", "folded_eager")
    matched_ok = wins_test("custom_graph", "folded_graph")
    best = "folded_graph" if graph_ok else "folded_eager"
    if custom_ok and matched_ok:
        best = "custom_graph"
    chosen = candidate if best == "custom_graph" else "folded"
    write_json(folder / "recommendation.json",
               {"mode": best, "plan": chosen, "choices": plans[chosen],
                "rule": "Require 2% lower median and 5/7 wins to change incumbent",
                "uses_graph": best.endswith("_graph")})
    print("Recommended:", best, "| plan:", chosen)
    print("Original choices.json unchanged.")


if __name__ == "__main__":
    main()
