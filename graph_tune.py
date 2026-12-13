"""Tune and validate batch-one MobileNetV2 directly from source and weights."""
import csv
import hashlib
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import torch
from src.graphs import Replay, measure, evidence
from run import RESULTS, fingerprint, write_json
from src.model import Network, files, image, close, variant
from src.driver import Engine

METHODS = ("torch", "fused", "tile16", "tile32")
REPEAT = 32
TRIALS = 9


def capture_calls(op, x):
    # Same input for each call. No inter-layer dependencies or per-call Python
    # dispatch in the timed graph. The layer input is already in GPU memory.
    def repeated(q):
        for _ in range(REPEAT):
            y = op(q)
        return y
    return Replay(repeated, x)


def device_us(path):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(8):
        path.graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (8 * REPEAT)


def tune_one(x, layer, engine, rng):
    probes = [x, torch.randn_like(x) * 15, torch.zeros_like(x)]
    probes[-1][:, :, 0, 0] = 10
    probes[-1][:, :, -1, -1] = -10
    targets = [layer(q) for q in probes]
    paths, checks = {}, []
    for name in METHODS:
        op = variant(name, layer, engine)
        path = capture_calls(op, x)
        errors, passed = [], True
        for q, ref in zip(probes, targets):
            y = path(q)
            errors.append((ref-y).abs().max().item())
            passed = close(ref, y) and passed
        checks.append([name, passed, max(errors)])
        if passed:
            paths[name] = path
            path(x)
            for _ in range(5):
                path.graph.replay()
    torch.cuda.synchronize()
    if "torch" not in paths:
        raise RuntimeError("Graph reference failed validation")
    samples = {name: [] for name in paths}
    raw = []
    for r in range(TRIALS):
        order = list(paths)
        rng.shuffle(order)
        for i, name in enumerate(order):
            us = device_us(paths[name])
            samples[name].append(us)
            raw.append([r+1, i+1, name, us])
    med = {k: median(v) for k, v in samples.items()}
    return med, min(med, key=med.get), checks, raw


def save(folder, name, header, rows):
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def tune(net, engine, folder):
    rng = random.Random(1601)
    plan, table, checks, raw = {}, [], [], []
    print("Layer graph timings in us | 9 trials | lowest valid median")
    print("Shape         N    torch    fused   tile16   tile32   Pick")
    for key, (x, layer) in net.samples.items():
        med, pick, details, times = tune_one(x, layer, engine, rng)
        plan[key] = pick
        count = net.keys.count(key)
        table.append([key, count, *[med.get(n) for n in METHODS], pick])
        checks.extend([[key, *row] for row in details])
        raw.extend([[key, *row] for row in times])
        cells = "".join(f"{med[n]:9.3f}" if n in med else "   REJECT" for n in METHODS)
        print(f"{key:13}{count:2}{cells}   {pick}", flush=True)
    save(folder, "layers", ["shape","calls",*METHODS,"pick"], table)
    save(folder, "checks", ["shape","method","passed","max_error"], checks)
    save(folder, "trials", ["shape","trial","order","method","us"], raw)
    print("Valid pairs:", sum(r[2] for r in checks), "/", len(checks))
    print("Across 17 calls:", dict(Counter(plan[k] for k in net.keys)))
    return plan


def group_plans(plans):
    unique, aliases = {}, {}
    for label, mapping in plans.items():
        name = next((k for k,v in unique.items() if mapping == v), label)
        aliases[label] = name
        unique[name] = mapping
    return unique, aliases


def validate(paths, rows, inputs, refs, folder):
    records, passed = [], {}
    for name, fn in paths.items():
        good = 0
        for row, q, ref in zip(rows, inputs, refs):
            y = fn(q)
            a, b = ref.argmax().item(), y.argmax().item()
            ok = close(ref, y)
            good += int(ok and a == b)
            records.append([name,row["filename"],a,b,ok,(ref-y).abs().max().item()])
        passed[name] = good
        print(f"{name:16} {good}/100", flush=True)
    save(folder, "validation", ["method","image","reference","prediction","within_tolerance","max_error"], records)
    if min(passed.values()) != 100:
        raise SystemExit("Validation failed. Inspect validation.csv before reporting speed.")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the NVIDIA GPU and PyTorch installation.")
    info = fingerprint()
    folder = RESULTS / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_graph_tune")
    folder.mkdir(parents=True)
    print("Graph-aware tuning |", info["gpu"], "| FP32 | batch 1")
    print(folder.name)
    write_json(folder/"environment.json", info)
    script = Path(__file__)
    write_json(folder/"scripts.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in [script, script.parent / "src/graphs.py"]})
    rows = files()
    if len(rows) != 100 or len({r["sha256"] for r in rows}) != 100:
        raise ValueError("Expected 100 distinct images")
    inputs = [image(row).cuda() for row in rows]
    x = inputs[0]
    net = Network(x)
    refs = [net.original(q) for q in inputs]
    torch.cuda.synchronize()
    t = time.perf_counter()
    engine = Engine(torch)
    plan = tune(net, engine, folder)
    elapsed = time.perf_counter()-t
    print(f"Tuning including compilation: {elapsed:.2f} s")
    plans = {"folded_graph": dict.fromkeys(plan, "torch"),
             "fused_graph": dict.fromkeys(plan, "fused"),
             "shape_graph": plan}
    unique, aliases = group_plans(plans)
    write_json(folder/"plans.json", {"plans": plans, "aliases":aliases, "tune_s":elapsed})
    # net.bind mutates the same module. Capture before binding the next plan.
    # net.blocks retains parameters and each Replay owns its input and output.
    paths = {"original_graph": Replay(net.original, x)}
    for name, mapping in unique.items():
        model = net.bind(mapping, engine)
        paths[name] = Replay(model, x)
    print("Full graphs | tolerance and top-1 agreement")
    validate(paths, rows, inputs, refs, folder)
    for k,v in aliases.items():
        if k != v:
            print(k, "identical to", v, "| measured once")
    paths["original_eager"] = net.original
    stats, rounds = measure(paths, x, folder, "test", 7, 100, 1602, write_json)
    print("Full model | GPU input | 700 requests each | median and p95 in ms")
    print("Method              Median       p95    Images/s")
    for name,(m,p,h) in stats.items():
        print(f"{name:17}{m:10.5f}{p:10.4f}{h:12.2f}")
    shape = aliases["shape_graph"]
    comparisons = []
    for label in ("fused_graph","folded_graph"):
        control = aliases[label]
        if shape == control:
            print("Shape vs", label, "| identical plan")
            continue
        delta,wins = evidence(shape,control,stats,rounds)
        comparisons.append([label,delta,wins])
        print(f"Shape vs {label}: {delta:+.2f}% latency | {wins}/7 wins")
    save(folder,"shape_comparison",["control","latency_change_pct","round_wins"], comparisons)
    best = min(stats, key=lambda k: stats[k][0])
    print("Lowest measured median:",best)
    write_json(folder/"lowest_median.json", {"method":best,"choices":unique.get(best),
                                            "equivalent_plans":[k for k,v in aliases.items() if v==best]})
    print("Saved results in", folder)


if __name__ == "__main__":
    main()
