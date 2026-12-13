"""Local inputs and depthwise replacements for batch-one inference."""

import csv
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights/mobilenet_v2-7ebf99e0.pth"
DIGEST = "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"
WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V2
PREPROCESS = WEIGHTS.transforms()
LABELS = WEIGHTS.meta["categories"]


def files():
    with (ROOT / "data/image_manifest.csv").open() as f:
        return list(csv.DictReader(f))


def image(row):
    path = ROOT / "data/images" / row["filename"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Checksum failed for {path.name}")
    with Image.open(path) as im:
        return PREPROCESS(im.convert("RGB")).unsqueeze(0).contiguous()


def load(device):
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Checkpoint checksum mismatch")
    model = mobilenet_v2(weights=None)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def close(x, y):
    return torch.allclose(x, y, rtol=1e-4, atol=1e-5)


class CudaLayer(nn.Module):
    def __init__(self, engine, method, conv):
        super().__init__()
        self.engine, self.method, self.conv = engine, method, conv

    def forward(self, x):
        op = self.conv
        return self.engine.run(self.method, x, op.weight, op.bias, op.stride[0])


def variant(method, layer, engine):
    if method == "torch":
        return layer
    if method not in {"separate", "fused", "tile16", "tile32", "column"}:
        raise ValueError(method)
    return CudaLayer(engine, method, layer[0])


class Network:
    """Keep an unmodified reference. Bind a path outside the timed loop."""

    def __init__(self, x):
        import copy

        self.original = load(x.device)
        self.model = copy.deepcopy(self.original)
        self.blocks = []
        self.samples = {}
        self.keys = []
        handles = []

        def capture(layer, args, output):
            a = args[0]
            key = f"{a.shape[2]}x{a.shape[1]}_s{layer[0].stride[0]}"
            self.keys.append(key)
            self.samples.setdefault(key, (a.detach().clone(), layer))

        for parent in list(self.model.modules()):
            if not isinstance(parent, nn.Sequential):
                continue
            for index, u in enumerate(parent):
                if not isinstance(u, nn.Sequential) or len(u) != 3:
                    continue
                conv, bn, act = u
                if not (
                    isinstance(conv, nn.Conv2d)
                    and isinstance(bn, nn.BatchNorm2d)
                    and isinstance(act, nn.ReLU6)
                ):
                    continue
                if (
                    conv.groups != conv.in_channels
                    or conv.in_channels != conv.out_channels
                    or conv.kernel_size != (3, 3)
                ):
                    continue
                merged = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
                layer = nn.Sequential(merged, nn.ReLU6(inplace=True)).eval()
                parent[index] = layer
                self.blocks.append((parent, index, layer))
                handles.append(layer.register_forward_hook(capture))
        output = self.model(x)
        for h in handles:
            h.remove()
        if len(self.keys) != 17 or len(self.samples) != 10:
            raise ValueError("Unexpected MobileNetV2 structure")
        self.fold_error = (output - self.original(x)).abs().max().item()

    def bind(self, mapping, engine):
        """Install one measured implementation for each depthwise input shape."""
        if set(mapping) != set(self.keys):
            raise ValueError("Kernel mapping does not cover the network shapes")
        for key, (parent, i, layer) in zip(self.keys, self.blocks):
            parent[i] = variant(mapping[key], layer, engine)
        return self.model
