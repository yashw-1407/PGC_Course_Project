"""Run one MobileNetV2 experiment per command."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import torchvision

from src.driver import Engine
from src.experiments import STUDIES, study
from src.metrics import latency, summary
from src.model import LABELS, ROOT, Network, files, image, load

STAGES = ["check", "data", "baseline", "shapes", *STUDIES]
RESULTS = ROOT / "results"


def fingerprint():
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = "unknown"
    sources = [
        Path(__file__),
        *sorted((ROOT / "src").glob("*.py")),
        ROOT / "cuda/kernels.cu",
        ROOT / "data/image_manifest.csv",
    ]
    return {
        "gpu": torch.cuda.get_device_name(),
        "driver": driver,
        "capability": list(torch.cuda.get_device_capability()),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "model": "MobileNetV2 IMAGENET1K_V2",
        "input": "1 x 3 x 224 x 224 FP32 NCHW",
        "sha256": hashlib.sha256(
            b"".join(path.read_bytes() for path in sources)
        ).hexdigest(),
    }


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf8")
    temp.replace(path)


@torch.inference_mode()
def run(stage):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = files()
    folder = RESULTS / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + stage)
    folder.mkdir(parents=True)

    def save(name, header, values):
        with (folder / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(values)

    print("MobileNetV2 |", stage, "|", folder.name)
    if stage == "data":
        counts = Counter(r["synset"] for r in rows)
        for row in rows:
            if image(row).shape != (1, 3, 224, 224):
                raise ValueError(row["filename"])
        if len({r["sha256"] for r in rows}) != 100 or len(rows) != 100:
            raise ValueError("Expected 100 unique inputs")
        print("Imagenette | validation images | verified SHA-256")
        for key, n in sorted(counts.items()):
            print(key, n)
        print(len(rows), "images |", len(counts), "classes | 224 x 224 RGB")
        save("dataset", ["synset", "count"], sorted(counts.items()))
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check your Python environment.")
    info = fingerprint()
    write_json(folder / "environment.json", info)
    print(info["gpu"], "| CUDA", info["cuda"], "| FP32 | batch 1")
    if stage == "check":
        for k, v in info.items():
            if k != "sha256":
                print(f"{k:14} {v}")
        print(
            "GPU memory (MiB)",
            torch.cuda.get_device_properties(0).total_memory // 2**20,
        )
        torch.ones(1, device="cuda")
        Engine(torch)
        print("CUDA compilation and module loading passed")
        return
    x = image(rows[0]).cuda()
    if stage == "baseline":
        model = load("cuda")
        y = model(x)
        if not torch.isfinite(y).all():
            raise ValueError("Invalid scores")
        print("Pretrained MobileNetV2 |", rows[0]["filename"])
        print("Predicted class:", LABELS[y.argmax().item()])
        v = latency(model, x)
        print("50 warm-ups | 200 timed calls | input on GPU")
        print("Median {:.5f} ms | p95 {:.4f} ms | {:.2f} images/s".format(*summary(v)))
        save("baseline", ["ms"], [(t,) for t in v])
        return
    net = Network(x)
    if stage == "shapes":
        print("Depthwise 3x3 | padding 1 | ReLU6")
        print("Shape             Calls   Output grid")
        for key, count in Counter(net.keys).items():
            a, op = net.samples[key]
            d = op(a).size(-1)
            print(f"{key:18}{count:4}    {d} x {d}")
        print(len(net.keys), "calls |", len(net.samples), "unique configurations")
        print(f"Max score difference after folding: {net.fold_error:.6g}")
        save("shapes", ["layer", "shape"], enumerate(net.keys, 1))
        return
    study(net, Engine(torch), stage, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
